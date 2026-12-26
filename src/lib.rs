//! **faster-tinyasr**: speech-to-text for English or Portuguese, with the model baked into the library.
//!
//! No model files, no dependencies, no network: link the crate and transcribe.
//!
//! ```no_run
//! use faster_tinyasr::{Asr, Event, Lang};
//!
//! // a file (WAV natively; mp3, ogg/opus, m4a, ... through ffmpeg if it is installed) or bytes
//! let asr = Asr::new(Lang::Pt);
//! println!("{}", asr.transcribe_file("fala.wav")?.text());
//!
//! // live audio, 16 kHz mono
//! let mut stream = asr.stream();
//! # let chunk = vec![0.0f32; 1600];
//! for event in stream.push(&chunk) {
//!     match event {
//!         Event::Partial(words) => print!("\r{}", words.text()),
//!         Event::Final(segment) => println!("\r{}", segment.text()),
//!     }
//! }
//! let last = stream.finish();
//! # Ok::<(), faster_tinyasr::Error>(())
//! ```
//!
//! The engine and the model weights derive from TinyASR (<https://github.com/dkaraush/tinyasr>), GPL-3.0-or-later.

#![deny(unsafe_code)]

#[cfg(target_endian = "big")]
compile_error!("the baked model is little-endian");

pub mod audio;
mod blob;
#[doc(hidden)]
pub mod cli;
mod fbank;
mod file;
mod kernels;
mod model;
mod par;
mod pool;
mod session;
mod text;
mod vad;

use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::{Arc, OnceLock};

use audio::{Resampler, Source};
use par::Exec;

/// Sample rate the recognizer works at; other rates are resampled.
pub const SAMPLE_RATE: u32 = 16_000;

/// Beam width of the decoding that produces final text (1: greedy).
pub const DEFAULT_BEAM: usize = 4;

const MAGIC: &[u8; 8] = b"FTASR001";

#[repr(C, align(64))]
struct Aligned<T: ?Sized>(T);

#[cfg(not(feature = "bake"))]
static BAKED: &Aligned<[u8]> = &Aligned(*include_bytes!("../models/tinyasr-en-pt.bin"));
// the converter builds the library before the baked file exists
#[cfg(feature = "bake")]
static BAKED: &Aligned<[u8]> = &Aligned([]);

pub(crate) struct Models {
    pub asr: model::Model,
    pub vad: vad::Vad,
}

impl Models {
    /// P(the speaker has finished) at the end of `turn`; None for a turn too short to decode.
    pub(crate) fn eou(&self, turn: &[f32], lang: usize) -> Option<f32> {
        let (enc, te) = self.asr.encode_audio(turn, lang)?;
        self.asr.head_on(&enc, te, lang).1
    }
}

/// The models, pointing into the binary's read-only data (set up once, in microseconds).
fn models() -> &'static Models {
    static MODELS: OnceLock<Models> = OnceLock::new();
    MODELS.get_or_init(|| {
        let b: &'static [u8] = &BAKED.0;
        assert!(b.starts_with(MAGIC), "no baked model in this build (built with the `bake` feature?)");
        let mut r = blob::Reader::new(b);
        let magic: [u8; 8] = std::array::from_fn(|_| <u8 as blob::Blob>::get(&mut r));
        debug_assert_eq!(&magic, MAGIC);
        let m = Models { asr: model::Model::baked(&mut r), vad: blob::Blob::get(&mut r) };
        assert!(r.finished(), "baked model: trailing bytes");
        m
    })
}

/// Converts TinyASR's `en-es-it-pt.tzf` and `silero_vad.onnx` into the baked model (`tools/bake.sh`).
#[cfg(feature = "bake")]
pub fn bake(tzf: &[u8], onnx: &[u8]) -> Result<Vec<u8>, &'static str> {
    use blob::Blob;
    let mut w = blob::Writer(MAGIC.to_vec());
    model::Model::convert(tzf)?.put(&mut w);
    vad::Vad::convert(onnx)?.put(&mut w);
    Ok(w.0)
}

/// Runs `body` with the given threads, then frees the pass's temporary buffers.
pub(crate) fn with_exec<R>(exec: Option<&Arc<Exec>>, body: impl FnOnce() -> R) -> R {
    let r = par::enter(exec, body);
    pool::clear();
    r
}

/// A thread count for low latency on this machine: up to 4, leaving half of the CPUs alone.
pub fn auto_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 4))
}

/// The language of the speech. It is never detected: the recognizer writes in the one it is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    En,
    Pt,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::Pt => "pt",
        }
    }

    fn index(self) -> usize {
        let m = models();
        m.asr.langs.iter().position(|c| c == self.code()).expect("baked language")
    }
}

impl FromStr for Lang {
    type Err = Error;

    /// "en", "en-US", "english", "pt", "pt_BR", "portuguese", ... (any case).
    fn from_str(s: &str) -> Result<Lang, Error> {
        let s = s.trim().to_ascii_lowercase();
        match s.split(['-', '_']).next().unwrap_or("") {
            "en" | "english" => Ok(Lang::En),
            "pt" | "portuguese" | "português" | "portugues" => Ok(Lang::Pt),
            _ => Err(Error(format!("unsupported language {s:?}: expected \"en\" or \"pt\""))),
        }
    }
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// What can go wrong: reading or decoding the audio.
#[derive(Debug, Clone)]
pub struct Error(pub(crate) String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// A word with its punctuation and times (seconds from the start of the audio).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
}

/// A run of words, usually a sentence.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Segment {
    pub words: Vec<Word>,
}

fn join(words: &[Word]) -> String {
    words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
}

impl Segment {
    pub fn text(&self) -> String {
        join(&self.words)
    }
    pub fn start(&self) -> f32 {
        self.words.first().map_or(0.0, |w| w.start)
    }
    pub fn end(&self) -> f32 {
        self.words.last().map_or(0.0, |w| w.end)
    }
}

/// The transcription of a whole recording.
#[derive(Clone, Debug, Default)]
pub struct Transcript {
    pub segments: Vec<Segment>,
    /// Length of the audio (s).
    pub duration: f32,
}

impl Transcript {
    pub fn text(&self) -> String {
        self.segments.iter().map(Segment::text).collect::<Vec<_>>().join(" ")
    }
    pub fn words(&self) -> impl Iterator<Item = &Word> {
        self.segments.iter().flat_map(|s| &s.words)
    }
}

/// What a live stream reports, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The words not final yet; replaces the previous `Partial`.
    Partial(Segment),
    /// Final words, after all earlier ones; they never change (and replace the partial text they came from).
    Final(Segment),
}

/// A recognizer for one language. Cheap to create and clone; every clone and stream shares the one baked model, so
/// it can be used from many threads at once.
#[derive(Clone)]
pub struct Asr {
    lang: Lang,
    beam: usize,
    exec: Option<Arc<Exec>>,
}

impl Asr {
    pub fn new(lang: Lang) -> Asr {
        models();
        Asr { lang, beam: DEFAULT_BEAM, exec: None }
    }

    pub fn lang(&self) -> Lang {
        self.lang
    }

    /// Beam width for final text: 1 is greedy (fastest), [`DEFAULT_BEAM`] a little more accurate.
    pub fn with_beam(mut self, beam: usize) -> Asr {
        self.beam = beam.clamp(1, 16);
        self
    }

    /// Split the bigger matrix products over this many threads (default 1: only the calling thread). Same results for
    /// any number. To transcribe many files, one thread each on separate `Asr` clones scales better.
    pub fn with_threads(mut self, threads: usize) -> Asr {
        self.exec = (threads > 1).then(|| Arc::new(Exec::Pool(par::Pool::new(threads))));
        self
    }

    /// An incremental transcription of a recording of any length, in constant memory.
    pub fn transcriber(&self) -> Transcriber {
        Transcriber { inner: file::Transcription::new(models(), self.lang.index(), self.beam, self.exec.clone()) }
    }

    /// Transcribes 16 kHz mono samples in [-1, 1].
    pub fn transcribe(&self, pcm: &[f32]) -> Transcript {
        let mut t = self.transcriber();
        let mut segments = t.push(pcm);
        segments.extend(t.finish());
        Transcript { segments, duration: t.duration() }
    }

    /// Transcribes mono samples at any sample rate.
    pub fn transcribe_at(&self, pcm: &[f32], sample_rate: u32) -> Result<Transcript, Error> {
        Ok(self.transcribe(&Resampler::whole(pcm, sample_rate)?))
    }

    /// Transcribes an audio file, read piece by piece: memory does not grow with its length.
    pub fn transcribe_file(&self, path: impl AsRef<Path>) -> Result<Transcript, Error> {
        self.transcribe_source(Source::file(path.as_ref())?)
    }

    /// Transcribes the bytes of an audio file (WAV natively, other formats through ffmpeg).
    pub fn transcribe_bytes(&self, bytes: &[u8]) -> Result<Transcript, Error> {
        self.transcribe_source(Source::bytes(bytes)?)
    }

    /// Transcribes everything an audio [`Source`] has.
    pub fn transcribe_source(&self, mut source: Source) -> Result<Transcript, Error> {
        let mut t = self.transcriber();
        let mut segments = Vec::new();
        while let Some(chunk) = source.read()? {
            segments.extend(t.push(&chunk));
        }
        segments.extend(t.finish());
        Ok(Transcript { segments, duration: t.duration() })
    }

    /// A live stream of 16 kHz mono audio.
    pub fn stream(&self) -> Stream {
        self.stream_with(StreamConfig::default()).expect("the default config is valid")
    }

    pub fn stream_with(&self, config: StreamConfig) -> Result<Stream, Error> {
        let opt = session::SessionOptions {
            beam: self.beam,
            interim_beam: config.interim_beam.clamp(1, self.beam),
            refine: (config.refine_every.max(0.32) * SAMPLE_RATE as f32) as i64,
        };
        Ok(Stream {
            resampler: (config.sample_rate != SAMPLE_RATE).then(|| Resampler::new(config.sample_rate)).transpose()?,
            session: session::Session::new(models(), self.lang.index(), opt, self.exec.clone()),
        })
    }
}

/// An incremental transcription: feed audio with [`push`](Self::push), get sentences as they are recognized.
pub struct Transcriber {
    inner: file::Transcription,
}

impl Transcriber {
    /// Feed 16 kHz mono samples (any amount); returns the segments that are now complete.
    pub fn push(&mut self, pcm: &[f32]) -> Vec<Segment> {
        self.inner.push(pcm);
        self.drain()
    }

    /// End of audio: returns the remaining segments.
    pub fn finish(&mut self) -> Vec<Segment> {
        self.inner.finish();
        self.drain()
    }

    /// Seconds of audio fed so far.
    pub fn duration(&self) -> f32 {
        self.inner.duration()
    }

    fn drain(&mut self) -> Vec<Segment> {
        (&mut self.inner).map(|words| Segment { words }).filter(|s| !s.words.is_empty()).collect()
    }
}

/// Settings of a live stream.
#[derive(Clone, Copy, Debug)]
pub struct StreamConfig {
    /// Sample rate of the audio pushed (resampled to 16 kHz).
    pub sample_rate: u32,
    /// During uninterrupted speech, decode the open sentence again with full context this often (s). Lower: partial
    /// text is corrected sooner, at more CPU. Pauses trigger it anyway.
    pub refine_every: f32,
    /// Beam width of those interim decodes (final text uses the recognizer's beam).
    pub interim_beam: usize,
}

impl Default for StreamConfig {
    fn default() -> StreamConfig {
        StreamConfig { sample_rate: SAMPLE_RATE, refine_every: 4.0, interim_beam: 1 }
    }
}

/// A live recognition. Push audio as it arrives; sentences become final at the speaker's pauses.
pub struct Stream {
    resampler: Option<Resampler>,
    session: session::Session,
}

impl Stream {
    /// Feed mono samples in [-1, 1] (any amount); returns what changed.
    pub fn push(&mut self, pcm: &[f32]) -> Vec<Event> {
        let raw = match &mut self.resampler {
            Some(r) => {
                let x = r.push(pcm);
                self.session.push(&x)
            }
            None => self.session.push(pcm),
        };
        events(raw)
    }

    /// Feed 16-bit samples.
    pub fn push_i16(&mut self, pcm: &[i16]) -> Vec<Event> {
        let x: Vec<f32> = pcm.iter().map(|&v| v as f32 / 32768.0).collect();
        self.push(&x)
    }

    /// End of audio: everything open becomes final. Nothing more is reported afterwards.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if let Some(r) = &mut self.resampler {
            let tail = r.finish();
            out = events(self.session.push(&tail));
        }
        out.extend(events(self.session.finish()));
        out
    }
}

fn events(raw: Vec<session::Raw>) -> Vec<Event> {
    raw.into_iter()
        .map(|e| match e {
            session::Raw::Commit(words) => Event::Final(Segment { words }),
            session::Raw::Partial { mut open, tail } => {
                open.extend(tail);
                Event::Partial(Segment { words: open })
            }
        })
        .collect()
}
