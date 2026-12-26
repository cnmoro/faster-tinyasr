//! Python bindings of faster-tinyasr. Inference runs with the GIL released.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use faster_tinyasr as core;
use faster_tinyasr::audio::{Encoding, Source};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyMemoryView, PyString};

fn value_error(e: core::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(frozen, get_all, skip_from_py_object)]
#[derive(Clone)]
struct Word {
    text: String,
    start: f32,
    end: f32,
}

#[pymethods]
impl Word {
    fn __repr__(&self) -> String {
        format!("Word({:?}, {:.2}, {:.2})", self.text, self.start, self.end)
    }
}

fn words(s: &core::Segment) -> Vec<Word> {
    s.words.iter().map(|w| Word { text: w.text.clone(), start: w.start, end: w.end }).collect()
}

#[pyclass(frozen, get_all, skip_from_py_object)]
#[derive(Clone)]
struct Segment {
    text: String,
    start: f32,
    end: f32,
    words: Vec<Word>,
}

#[pymethods]
impl Segment {
    fn __repr__(&self) -> String {
        format!("Segment({:.2}-{:.2}, {:?})", self.start, self.end, self.text)
    }
    fn __str__(&self) -> &str {
        &self.text
    }
}

fn segment(s: core::Segment) -> Segment {
    Segment { text: s.text(), start: s.start(), end: s.end(), words: words(&s) }
}

#[pyclass(frozen, get_all)]
struct Transcript {
    text: String,
    duration: f32,
    segments: Vec<Segment>,
}

#[pymethods]
impl Transcript {
    fn __repr__(&self) -> String {
        format!("Transcript({:.2}s, {:?})", self.duration, self.text)
    }
    fn __str__(&self) -> &str {
        &self.text
    }
}

#[pyclass(frozen, get_all, skip_from_py_object)]
#[derive(Clone)]
struct Event {
    r#type: String,
    text: String,
    start: f32,
    end: f32,
    words: Vec<Word>,
}

#[pymethods]
impl Event {
    #[getter]
    fn is_final(&self) -> bool {
        self.r#type == "final"
    }
    fn __repr__(&self) -> String {
        format!("Event({}, {:?})", self.r#type, self.text)
    }
}

fn events(list: Vec<core::Event>) -> Vec<Event> {
    list.into_iter()
        .map(|e| {
            let (kind, s) = match e {
                core::Event::Partial(s) => ("partial", s),
                core::Event::Final(s) => ("final", s),
            };
            Event { r#type: kind.into(), text: s.text(), start: s.start(), end: s.end(), words: words(&s) }
        })
        .collect()
}

fn is_bytes(x: &Bound<PyAny>) -> bool {
    x.is_instance_of::<PyBytes>() || x.is_instance_of::<PyByteArray>() || x.is_instance_of::<PyMemoryView>()
}

/// The bytes of a bytes-like object (a memoryview of any item type gives its raw bytes).
fn raw_bytes(x: &Bound<PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(b) = x.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    if let Ok(b) = x.cast::<PyByteArray>() {
        return Ok(b.to_vec());
    }
    Ok(x.call_method0("tobytes")?.cast::<PyBytes>()?.as_bytes().to_vec())
}

fn s16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect()
}

/// Mono samples from a numpy array (or anything with dtype and tobytes), or a sequence of floats.
fn samples(x: &Bound<PyAny>) -> PyResult<Vec<f32>> {
    let Ok(dtype) = x.getattr("dtype") else {
        return x.extract::<Vec<f32>>().map_err(|_| PyTypeError::new_err("expected a numpy array or a sequence of floats"));
    };
    let shape: Vec<usize> = x.getattr("shape")?.extract()?;
    if shape.iter().filter(|&&d| d > 1).count() > 1 {
        return Err(PyValueError::new_err(format!("audio must be mono, got shape {shape:?}")));
    }
    let kind: String = dtype.getattr("kind")?.extract()?;
    let size: usize = dtype.getattr("itemsize")?.extract()?;
    let native: bool = dtype.getattr("isnative")?.extract()?;
    let b = raw_bytes(&x.call_method0("tobytes")?)?;
    match (kind.as_str(), size, native) {
        ("f", 4, true) => Ok(b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect()),
        ("f", 8, true) => Ok(b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap()) as f32).collect()),
        ("i", 2, true) => Ok(b.chunks_exact(2).map(|c| i16::from_ne_bytes([c[0], c[1]]) as f32 / 32768.0).collect()),
        _ => Err(PyTypeError::new_err("audio arrays must be float32, float64 or int16")),
    }
}

/// What `transcribe` / `segments` was given.
enum Input {
    Source(Box<Source>),
    Samples(Vec<f32>),
}

fn input(x: &Bound<PyAny>, sample_rate: Option<u32>) -> PyResult<Input> {
    if is_bytes(x) {
        let b = raw_bytes(x)?;
        return Ok(Input::Source(Box::new(match sample_rate {
            Some(rate) => Source::raw(Cursor::new(b), Encoding::S16, rate),
            None => Source::reader(Cursor::new(b)),
        }
        .map_err(value_error)?)));
    }
    // str or os.PathLike
    if x.hasattr("__fspath__")? || x.is_instance_of::<PyString>() {
        if sample_rate.is_some() {
            return Err(PyValueError::new_err("sample_rate applies to samples, not to files"));
        }
        let path: PathBuf = x.extract()?;
        return Ok(Input::Source(Box::new(Source::file(&path).map_err(value_error)?)));
    }
    let x = samples(x)?;
    Ok(Input::Samples(match sample_rate {
        Some(rate) => core::audio::Resampler::whole(&x, rate).map_err(value_error)?,
        None => x,
    }))
}

/// Segments of one recording, decoded as they are asked for.
#[pyclass]
struct SegmentIterator(Mutex<Pending>); // the Mutex only makes it Sync

struct Pending {
    transcriber: core::Transcriber,
    input: Option<Input>,
    ready: VecDeque<core::Segment>,
}

impl SegmentIterator {
    fn pending(&mut self) -> &mut Pending {
        self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Pending {
    fn advance(&mut self) -> Result<Option<core::Segment>, core::Error> {
        loop {
            if let Some(s) = self.ready.pop_front() {
                return Ok(Some(s));
            }
            let segments = match &mut self.input {
                None => return Ok(None),
                Some(Input::Samples(x)) => {
                    let mut s = self.transcriber.push(x);
                    s.extend(self.transcriber.finish());
                    self.input = None;
                    s
                }
                Some(Input::Source(src)) => match src.read()? {
                    Some(chunk) => self.transcriber.push(&chunk),
                    None => {
                        self.input = None;
                        self.transcriber.finish()
                    }
                },
            };
            self.ready.extend(segments);
        }
    }
}

#[pymethods]
impl SegmentIterator {
    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }
    fn __next__(&mut self, py: Python) -> PyResult<Option<Segment>> {
        let p = self.pending();
        Ok(py.detach(|| p.advance()).map_err(value_error)?.map(segment))
    }
}

/// A live recognition.
#[pyclass]
struct Stream {
    inner: core::Stream,
    half: Option<u8>, // the odd byte of a split 16-bit sample
}

#[pymethods]
impl Stream {
    fn feed(&mut self, py: Python, audio: &Bound<PyAny>) -> PyResult<Vec<Event>> {
        let x = if is_bytes(audio) {
            // chunks from pipes and sockets may split a sample
            let mut b: Vec<u8> = self.half.take().into_iter().collect();
            b.extend(raw_bytes(audio)?);
            if b.len() % 2 == 1 {
                self.half = b.pop();
            }
            s16(&b)
        } else {
            samples(audio)?
        };
        Ok(events(py.detach(|| self.inner.push(&x))))
    }

    fn finish(&mut self, py: Python) -> Vec<Event> {
        events(py.detach(|| self.inner.finish()))
    }
}

/// A recognizer for one language: "en" or "pt".
#[pyclass(frozen)]
struct Recognizer {
    asr: core::Asr,
}

#[pymethods]
impl Recognizer {
    #[new]
    #[pyo3(signature = (lang, *, beam = core::DEFAULT_BEAM, threads = 0))]
    fn new(lang: &str, beam: usize, threads: usize) -> PyResult<Recognizer> {
        let lang: core::Lang = lang.parse().map_err(value_error)?;
        let threads = if threads == 0 { core::auto_threads() } else { threads };
        Ok(Recognizer { asr: core::Asr::new(lang).with_beam(beam).with_threads(threads) })
    }

    #[getter]
    fn lang(&self) -> &'static str {
        self.asr.lang().code()
    }

    #[pyo3(signature = (audio, sample_rate = None))]
    fn segments(&self, audio: &Bound<PyAny>, sample_rate: Option<u32>) -> PyResult<SegmentIterator> {
        let p = Pending { transcriber: self.asr.transcriber(), input: Some(input(audio, sample_rate)?), ready: VecDeque::new() };
        Ok(SegmentIterator(Mutex::new(p)))
    }

    #[pyo3(signature = (audio, sample_rate = None))]
    fn transcribe(&self, py: Python, audio: &Bound<PyAny>, sample_rate: Option<u32>) -> PyResult<Transcript> {
        let mut it = self.segments(audio, sample_rate)?;
        let p = it.pending();
        let segments = py
            .detach(|| {
                let mut all = Vec::new();
                while let Some(s) = p.advance()? {
                    all.push(s);
                }
                Ok(all)
            })
            .map_err(value_error)?;
        let duration = p.transcriber.duration();
        let segments: Vec<Segment> = segments.into_iter().map(segment).collect();
        let text = segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
        Ok(Transcript { text, duration, segments })
    }

    #[pyo3(signature = (sample_rate = core::SAMPLE_RATE, refine_every = 4.0))]
    fn stream(&self, sample_rate: u32, refine_every: f32) -> PyResult<Stream> {
        let config = core::StreamConfig { sample_rate, refine_every, ..Default::default() };
        Ok(Stream { inner: self.asr.stream_with(config).map_err(value_error)?, half: None })
    }
}

/// The `ftasr` command line; returns its exit status.
#[pyfunction]
fn _cli(py: Python, args: Vec<OsString>) -> u8 {
    py.detach(|| core::cli::run(args))
}

#[pymodule]
fn _faster_tinyasr(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_cli, m)?)?;
    m.add_class::<Recognizer>()?;
    m.add_class::<Stream>()?;
    m.add_class::<SegmentIterator>()?;
    m.add_class::<Transcript>()?;
    m.add_class::<Segment>()?;
    m.add_class::<Word>()?;
    m.add_class::<Event>()?;
    Ok(())
}
