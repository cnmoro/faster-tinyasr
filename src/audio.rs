//! Audio in: WAV (PCM, float, A-law, mu-law; any rate and channel count) read natively, everything else through the
//! `ffmpeg` program when it is installed. All of it streams, so memory does not depend on the length of a recording.

use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{Error, SAMPLE_RATE};

fn err(m: impl Into<String>) -> Error {
    Error(m.into())
}

/// Input frames read at a time (~1 s at 16 kHz).
const BLOCK: usize = 16_384;

/// A decoded audio input, read in blocks of 16 kHz mono samples.
pub struct Source {
    inner: Inner,
    resampler: Option<Resampler>,
    done: bool,
    _temp: Option<TempFile>,
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

enum Inner {
    Wav(Wav),
    /// Raw mono samples from a reader.
    Raw(Box<dyn Read + Send>, Encoding, Option<Child>),
}

impl Source {
    /// An audio file. `-` reads standard input.
    pub fn file(path: &Path) -> Result<Source, Error> {
        if path.as_os_str() == "-" {
            return Source::reader(std::io::stdin());
        }
        let mut f = std::fs::File::open(path).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let mut head = [0u8; 12];
        let n = read_full(&mut f, &mut head).map_err(|e| err(format!("{}: {e}", path.display())))?;
        if is_wav(&head[..n]) {
            let r = Cursor::new(head[..n].to_vec()).chain(std::io::BufReader::new(f));
            return Source::wav(Box::new(r));
        }
        let mut input = std::ffi::OsString::from("file:");
        input.push(path);
        let mut cmd = ffmpeg("file,pipe,crypto,data");
        cmd.arg("-i").arg(input).stdin(Stdio::null());
        Source::decoder(cmd, None)
    }

    /// The bytes of an audio file.
    pub fn bytes(bytes: &[u8]) -> Result<Source, Error> {
        Source::reader(Cursor::new(bytes.to_vec()))
    }

    /// An audio file arriving from a reader.
    pub fn reader(mut r: impl Read + Send + 'static) -> Result<Source, Error> {
        let mut head = [0u8; 12];
        let n = read_full(&mut r, &mut head).map_err(|e| err(format!("audio input: {e}")))?;
        if n == 0 {
            return Err(err("audio input is empty"));
        }
        let r = Cursor::new(head[..n].to_vec()).chain(r);
        if is_wav(&head[..n]) {
            return Source::wav(Box::new(r));
        }
        // MP4 / M4A keeps its index at the end as a rule: ffmpeg needs a seekable file for it
        if n == 12 && &head[4..8] == b"ftyp" {
            return Source::spooled(r);
        }
        // no file access: the bytes may come from an untrusted uploader (playlists can name other files)
        let mut cmd = ffmpeg("pipe,data");
        cmd.args(["-i", "pipe:0"]).stdin(Stdio::piped());
        Source::decoder(cmd, Some(Box::new(r)))
    }

    /// Copies an MP4 to a private temporary file, removed with the source.
    fn spooled(mut r: impl Read) -> Result<Source, Error> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let name = format!("ftasr-{}-{nanos}-{}.m4a", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let temp = TempFile(std::env::temp_dir().join(name));
        let fail = |e| err(format!("temporary file: {e}"));
        let mut open = std::fs::OpenOptions::new();
        open.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
        let mut f = open.open(&temp.0).map_err(fail)?;
        std::io::copy(&mut r, &mut f).map_err(fail)?;
        let mut input = std::ffi::OsString::from("file:");
        input.push(&temp.0);
        let mut cmd = ffmpeg("file");
        // the demuxer is forced, so the content cannot pose as a playlist that reads other files
        cmd.args(["-f", "mov", "-i"]).arg(input).stdin(Stdio::null());
        let mut source = Source::decoder(cmd, None)?;
        source._temp = Some(temp);
        Ok(source)
    }

    /// Headerless mono samples (little-endian) at `sample_rate`.
    pub fn raw(r: impl Read + Send + 'static, encoding: Encoding, sample_rate: u32) -> Result<Source, Error> {
        Ok(Source {
            inner: Inner::Raw(Box::new(r), encoding, None),
            resampler: (sample_rate != SAMPLE_RATE).then(|| Resampler::new(sample_rate)).transpose()?,
            done: false,
            _temp: None,
        })
    }

    fn wav(r: Box<dyn Read + Send>) -> Result<Source, Error> {
        let wav = Wav::open(r)?;
        let rate = wav.rate;
        Ok(Source { inner: Inner::Wav(wav), resampler: (rate != SAMPLE_RATE).then(|| Resampler::new(rate)).transpose()?, done: false, _temp: None })
    }

    fn decoder(mut cmd: Command, feed: Option<Box<dyn Read + Send>>) -> Result<Source, Error> {
        cmd.args(["-map", "0:a:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"]).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                err("not a WAV file, and ffmpeg (needed for other formats) is not installed")
            } else {
                err(format!("ffmpeg: {e}"))
            }
        })?;
        if let (Some(mut feed), Some(mut stdin)) = (feed, child.stdin.take()) {
            std::thread::spawn(move || {
                let mut buf = vec![0u8; 1 << 16];
                while let Ok(n @ 1..) = feed.read(&mut buf) {
                    if stdin.write_all(&buf[..n]).is_err() {
                        break;
                    }
                }
            });
        }
        let out: ChildStdout = child.stdout.take().ok_or_else(|| err("ffmpeg: no output"))?;
        Ok(Source { inner: Inner::Raw(Box::new(out), Encoding::S16, Some(child)), resampler: None, done: false, _temp: None })
    }

    /// The next block of 16 kHz mono samples; None at the end.
    pub fn read(&mut self) -> Result<Option<Vec<f32>>, Error> {
        loop {
            if self.done {
                return Ok(None);
            }
            let block = match &mut self.inner {
                Inner::Wav(w) => w.read()?,
                Inner::Raw(r, enc, child) => {
                    let width = enc.width();
                    let mut buf = vec![0u8; BLOCK / 4 * width];
                    // whatever has arrived (live input must not wait for a full block), in whole samples
                    let mut n = r.read(&mut buf).map_err(|e| err(format!("audio input: {e}")))?;
                    while n % width != 0 {
                        let k = r.read(&mut buf[n..]).map_err(|e| err(format!("audio input: {e}")))?;
                        if k == 0 {
                            break;
                        }
                        n += k;
                    }
                    if n == 0 {
                        if let Some(c) = child {
                            let status = c.wait().map_err(|e| err(format!("ffmpeg: {e}")))?;
                            if !status.success() {
                                return Err(err("ffmpeg could not decode this audio"));
                            }
                        }
                        None
                    } else {
                        Some(buf[..n].chunks_exact(width).map(|c| enc.sample(c)).collect())
                    }
                }
            };
            let out = match (block, &mut self.resampler) {
                (Some(x), Some(r)) => r.push(&x),
                (Some(x), None) => x,
                (None, r) => {
                    self.done = true;
                    r.as_mut().map(Resampler::finish).unwrap_or_default()
                }
            };
            if !out.is_empty() {
                return Ok(Some(out));
            }
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if let Inner::Raw(_, _, Some(child)) = &mut self.inner {
            if !self.done {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn ffmpeg(protocols: &str) -> Command {
    let mut c = Command::new("ffmpeg");
    c.args(["-hide_banner", "-loglevel", "error", "-protocol_whitelist", protocols]);
    c
}

fn is_wav(head: &[u8]) -> bool {
    head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WAVE"
}

fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

/// How a sample is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    U8,
    S16,
    S24,
    S32,
    F32,
    F64,
    ALaw,
    MuLaw,
}

impl Encoding {
    fn width(self) -> usize {
        match self {
            Encoding::U8 | Encoding::ALaw | Encoding::MuLaw => 1,
            Encoding::S16 => 2,
            Encoding::S24 => 3,
            Encoding::S32 | Encoding::F32 => 4,
            Encoding::F64 => 8,
        }
    }

    /// `c`: `width` bytes.
    fn sample(self, c: &[u8]) -> f32 {
        let v = match self {
            Encoding::U8 => (c[0] as f32 - 128.0) / 128.0,
            Encoding::S16 => i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0,
            Encoding::S24 => (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0,
            Encoding::S32 => i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0,
            Encoding::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            Encoding::F64 => f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32,
            Encoding::ALaw => alaw(c[0]) as f32 / 32768.0,
            Encoding::MuLaw => mulaw(c[0]) as f32 / 32768.0,
        };
        if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
    }
}

fn alaw(a: u8) -> i16 {
    let a = a ^ 0x55;
    let (seg, mut t) = ((a & 0x70) >> 4, ((a & 0x0f) as i16) << 4);
    t += if seg == 0 { 8 } else { 0x108 };
    if seg > 1 {
        t <<= seg - 1;
    }
    if a & 0x80 != 0 { t } else { -t }
}

fn mulaw(u: u8) -> i16 {
    let u = !u;
    let t = ((((u & 0x0f) as i16) << 3) + 0x84) << ((u & 0x70) >> 4);
    if u & 0x80 != 0 { 0x84 - t } else { t - 0x84 }
}

struct Wav {
    r: Box<dyn Read + Send>,
    enc: Encoding,
    channels: usize,
    rate: u32,
    left: u64, // bytes of the data chunk not read yet
}

impl Wav {
    fn open(mut r: Box<dyn Read + Send>) -> Result<Wav, Error> {
        let bad = |_| err("WAV: truncated header");
        let mut b = [0u8; 12];
        r.read_exact(&mut b).map_err(bad)?;
        let mut fmt = None;
        loop {
            let mut h = [0u8; 8];
            r.read_exact(&mut h).map_err(bad)?;
            let size = u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as u64;
            if &h[..4] == b"data" {
                let (tag, channels, rate, bits) = fmt.ok_or_else(|| err("WAV: no format chunk"))?;
                let enc = match (tag, bits) {
                    (1, 8) => Encoding::U8,
                    (1, 16) => Encoding::S16,
                    (1, 24) => Encoding::S24,
                    (1, 32) => Encoding::S32,
                    (3, 32) => Encoding::F32,
                    (3, 64) => Encoding::F64,
                    (6, 8) => Encoding::ALaw,
                    (7, 8) => Encoding::MuLaw,
                    _ => return Err(err(format!("WAV: unsupported encoding (format {tag}, {bits} bits)"))),
                };
                if channels == 0 || channels > 64 {
                    return Err(err("WAV: bad channel count"));
                }
                // recorders that stream do not know the size: 0 or all ones mean "to the end"
                let left = if size == 0 || size == u32::MAX as u64 { u64::MAX } else { size };
                return Ok(Wav { r, enc, channels, rate, left });
            }
            let padded = size + (size & 1);
            if &h[..4] == b"fmt " {
                if !(16..=1024).contains(&size) {
                    return Err(err("WAV: bad format chunk"));
                }
                let mut f = vec![0u8; padded as usize];
                r.read_exact(&mut f).map_err(bad)?;
                let le16 = |i: usize| u16::from_le_bytes([f[i], f[i + 1]]);
                let mut tag = le16(0);
                if tag == 0xfffe && size >= 26 {
                    tag = le16(24); // WAVE_FORMAT_EXTENSIBLE: the real format leads the GUID
                }
                fmt = Some((tag, le16(2) as usize, u32::from_le_bytes([f[4], f[5], f[6], f[7]]), le16(14)));
            } else if std::io::copy(&mut r.by_ref().take(padded), &mut std::io::sink()).map_err(|_| err("WAV: truncated"))? < padded {
                return Err(err("WAV: no data chunk"));
            }
        }
    }

    fn read(&mut self) -> Result<Option<Vec<f32>>, Error> {
        let width = self.enc.width();
        let frame = width * self.channels;
        let want = ((BLOCK * frame) as u64).min(self.left / frame as u64 * frame as u64) as usize;
        if want == 0 {
            return Ok(None);
        }
        let mut buf = vec![0u8; want];
        let n = read_full(&mut self.r, &mut buf).map_err(|e| err(format!("WAV: {e}")))?;
        self.left -= n as u64;
        if n < want {
            self.left = 0;
        }
        let ch = self.channels;
        let out: Vec<f32> = buf[..n / frame * frame]
            .chunks_exact(frame)
            .map(|f| f.chunks_exact(width).map(|c| self.enc.sample(c)).sum::<f32>() / ch as f32)
            .collect();
        Ok((!out.is_empty()).then_some(out))
    }
}

// ---------------------------------------------------------------------------------------------- resampling

/// Zero crossings of the sinc on each side.
const ZEROS: usize = 16;
/// Filter phases tabulated between two input samples (linearly interpolated).
const PHASES: usize = 256;

/// Streaming band-limited resampler to 16 kHz (Hann-windowed sinc).
pub struct Resampler {
    rate: u64,
    half: usize,    // filter taps on each side
    table: Vec<f32>, // (PHASES + 1) x 2 half
    buf: Vec<f32>,   // input from sample `start` - half on
    start: u64,      // input index of buf[half]
    out: u64,        // output samples produced
    total: u64,      // input samples received
}

impl Resampler {
    pub fn new(rate: u32) -> Result<Resampler, Error> {
        if !(1000..=768_000).contains(&rate) {
            return Err(err(format!("unsupported sample rate {rate} Hz")));
        }
        // cutoff (relative to the input's Nyquist): a little under the lower of the two Nyquists
        let cut = 0.94 * (SAMPLE_RATE as f64 / rate as f64).min(1.0);
        let half = (ZEROS as f64 / cut).ceil() as usize;
        let mut table = Vec::with_capacity((PHASES + 1) * 2 * half);
        for p in 0..=PHASES {
            let frac = p as f64 / PHASES as f64;
            let row: Vec<f64> = (0..2 * half)
                .map(|i| {
                    let t = i as f64 - (half as f64 - 1.0) - frac;
                    let x = std::f64::consts::PI * t * cut;
                    let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                    let w = if t.abs() >= half as f64 { 0.0 } else { 0.5 + 0.5 * (std::f64::consts::PI * t / half as f64).cos() };
                    sinc * w
                })
                .collect();
            let sum: f64 = row.iter().sum();
            table.extend(row.iter().map(|v| (v / sum) as f32));
        }
        Ok(Resampler { rate: rate as u64, half, table, buf: vec![0.0; half], start: 0, out: 0, total: 0 })
    }

    /// Resamples a complete signal.
    pub fn whole(x: &[f32], rate: u32) -> Result<Vec<f32>, Error> {
        if rate == SAMPLE_RATE {
            return Ok(x.to_vec());
        }
        let mut r = Resampler::new(rate)?;
        let mut out = r.push(x);
        out.extend(r.finish());
        Ok(out)
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        self.total += x.len() as u64;
        self.buf.extend_from_slice(x);
        self.run(u64::MAX)
    }

    /// The samples still held back by the filter.
    pub fn finish(&mut self) -> Vec<f32> {
        let end = (self.total * SAMPLE_RATE as u64).div_ceil(self.rate);
        self.buf.resize(self.buf.len() + self.half + 1, 0.0);
        self.run(end)
    }

    fn run(&mut self, end: u64) -> Vec<f32> {
        let (h, sr) = (self.half, SAMPLE_RATE as u64);
        let mut out = Vec::new();
        while self.out < end {
            // the output's place on the input's timeline: whole sample and fraction
            let num = self.out * self.rate;
            let (i, frac) = (num / sr, (num % sr) as f64 / sr as f64);
            let at = (i - self.start) as usize + 1; // first tap: input sample i - half + 1
            if at + 2 * h > self.buf.len() {
                break;
            }
            let p = frac * PHASES as f64;
            let (p0, a) = (p as usize, (p - p.floor()) as f32);
            let (lo, hi) = self.table[p0 * 2 * h..(p0 + 2) * 2 * h].split_at(2 * h);
            let v = self.buf[at..at + 2 * h].iter().zip(lo.iter().zip(hi)).map(|(x, (l, r))| x * (l + (r - l) * a)).sum();
            out.push(v);
            self.out += 1;
        }
        let keep_from = self.out * self.rate / sr;
        let drop = ((keep_from - self.start) as usize).min(self.buf.len().saturating_sub(h));
        self.buf.drain(..drop);
        self.start += drop as u64;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize).map(|i| 0.5 * (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin()).collect()
    }

    #[test]
    fn resamples_a_tone() {
        for rate in [8000, 22_050, 44_100, 48_000] {
            let out = Resampler::whole(&tone(rate, 1.0), rate).unwrap();
            assert_eq!(out.len(), 16_000, "{rate}");
            let want = tone(16_000, 1.0);
            let max = out.iter().zip(&want).skip(100).take(15_800).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max < 0.01, "{rate}: {max}");
        }
    }

    #[test]
    fn chunking_does_not_change_the_result() {
        let x = tone(44_100, 0.5);
        let mut r = Resampler::new(44_100).unwrap();
        let mut out: Vec<f32> = x.chunks(137).flat_map(|c| r.push(c)).collect();
        out.extend(r.finish());
        assert_eq!(out, Resampler::whole(&x, 44_100).unwrap());
    }

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut w = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        w.extend(tag.to_le_bytes());
        w.extend(channels.to_le_bytes());
        w.extend(rate.to_le_bytes());
        w.extend((rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        w.extend((channels * bits / 8).to_le_bytes());
        w.extend(bits.to_le_bytes());
        w.extend(b"data");
        w.extend((data.len() as u32).to_le_bytes());
        w.extend(data);
        w
    }

    fn all(bytes: &[u8]) -> Result<Vec<f32>, Error> {
        let mut s = Source::bytes(bytes)?;
        let mut out = Vec::new();
        while let Some(b) = s.read()? {
            out.extend(b);
        }
        Ok(out)
    }

    #[test]
    fn reads_wav() {
        let pcm: Vec<u8> = [16384i16, -16384, 8192, 8192].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(all(&wav(1, 1, 16_000, 16, &pcm)).unwrap(), [0.5, -0.5, 0.25, 0.25]);
        assert_eq!(all(&wav(1, 2, 16_000, 16, &pcm)).unwrap(), [0.0, 0.25]); // downmixed
        assert!(all(&wav(2, 1, 16_000, 4, &pcm)).is_err());
        assert!(all(b"RIFF\0\0\0\0WAVE").is_err());
        assert!(all(b"").is_err());
    }

    #[test]
    fn g711() {
        assert_eq!((mulaw(0xff), mulaw(0x7f), mulaw(0x00), mulaw(0x80)), (0, 0, -32124, 32124));
        assert_eq!((alaw(0xd5), alaw(0x55), alaw(0xaa), alaw(0x2a)), (8, -8, 32256, -32256));
    }
}
