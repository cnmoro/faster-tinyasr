//! The `ftasr` command line, shared by the Rust binary and the Python package.

use std::ffi::OsString;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::audio::{Encoding, Source};
use crate::{Asr, Event, Lang, Segment, StreamConfig, Transcript};

const HELP: &str = "ftasr - English / Portuguese speech to text

USAGE
  ftasr -l <en|pt> [options] FILE...    transcribe files (- reads standard input)
  ftasr -l <en|pt> --stream             live: raw 16-bit mono PCM on standard input
  ftasr -l <en|pt> --mic                live: from the microphone (arecord)

OPTIONS
  -l, --lang <en|pt>   language of the speech (or FTASR_LANG)
  -f, --format <fmt>   text (default), json, srt
  -r, --rate <hz>      sample rate of --stream input (default 16000)
      --beam <n>       beam width of final text, 1-16 (default 4; 1 is fastest)
      --threads <n>    threads per matrix product (default: up to 4; 1 uses the least CPU)
      --stats          print speed to standard error

WAV is read natively; other formats need ffmpeg.
Example: ffmpeg -loglevel error -i talk.mp3 -f s16le -ar 16000 -ac 1 - | ftasr -l en --stream";

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Text,
    Json,
    Srt,
}

struct Args {
    lang: Lang,
    format: Format,
    rate: u32,
    beam: usize,
    threads: usize,
    stats: bool,
    stream: bool,
    mic: bool,
    files: Vec<PathBuf>,
}

fn parse(args: impl Iterator<Item = OsString>) -> Result<Option<Args>, String> {
    let mut lang = std::env::var("FTASR_LANG").ok();
    let (mut format, mut rate, mut beam, mut threads) = (Format::Text, 16_000, crate::DEFAULT_BEAM, crate::auto_threads());
    let (mut stats, mut stream, mut mic) = (false, false, false);
    let mut files = Vec::new();
    let mut it = args;
    while let Some(a) = it.next() {
        let s = a.to_string_lossy().into_owned();
        let mut value = || it.next().and_then(|v| v.into_string().ok()).ok_or(format!("{s} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|_| format!("{s}: not a number: {v}"));
        match s.as_str() {
            "-h" | "--help" => return Ok(None),
            "-l" | "--lang" => lang = Some(value()?),
            "-f" | "--format" => {
                format = match value()?.as_str() {
                    "text" => Format::Text,
                    "json" => Format::Json,
                    "srt" => Format::Srt,
                    f => return Err(format!("unknown format {f}")),
                }
            }
            "-r" | "--rate" => rate = number(value()?)? as u32,
            "--beam" => beam = number(value()?)?,
            "--threads" => threads = number(value()?)?,
            "--stats" => stats = true,
            "--stream" => stream = true,
            "--mic" => mic = true,
            o if o.starts_with('-') && o != "-" => return Err(format!("unknown option {o}")),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let lang = lang.ok_or("which language? -l en or -l pt")?.parse::<Lang>().map_err(|e| e.to_string())?;
    if stream || mic {
        if !files.is_empty() {
            return Err("live modes take no files".into());
        }
    } else if files.is_empty() {
        return Err("no input (see --help)".into());
    }
    Ok(Some(Args { lang, format, rate, beam, threads, stats, stream, mic, files }))
}

/// Runs the command line with `args` (without the program name); returns the exit status.
pub fn run(args: impl IntoIterator<Item = OsString>) -> u8 {
    let args = match parse(args.into_iter()) {
        Ok(Some(a)) => a,
        Ok(None) => {
            println!("{HELP}");
            return 0;
        }
        Err(e) => {
            eprintln!("ftasr: {e}");
            return 2;
        }
    };
    let asr = Asr::new(args.lang).with_beam(args.beam).with_threads(args.threads);
    let r = if args.stream || args.mic { live(&asr, &args) } else { files(&asr, &args) };
    match r {
        Ok(true) => 0,
        Ok(false) => 1,
        // a closed pipe (| head) is not an error
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("ftasr: {e}");
            1
        }
    }
}

fn files(asr: &Asr, args: &Args) -> std::io::Result<bool> {
    let mut out = std::io::stdout().lock();
    let mut ok = true;
    for path in &args.files {
        let start = std::time::Instant::now();
        let t = match run_file(asr, path, args.format, &mut out, args.files.len() > 1) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("ftasr: {}: {e}", path.display());
                ok = false;
                continue;
            }
        };
        if args.stats {
            let secs = start.elapsed().as_secs_f32();
            eprintln!("{}: {:.1} s of audio in {secs:.2} s ({:.0}x real time)", path.display(), t.duration, t.duration / secs);
        }
    }
    Ok(ok)
}

/// Transcribes one file, writing text and SRT as the sentences come out.
fn run_file(asr: &Asr, path: &Path, format: Format, out: &mut impl Write, named: bool) -> Result<Transcript, String> {
    let mut source = Source::file(path).map_err(|e| e.to_string())?;
    let mut t = asr.transcriber();
    let mut all = Transcript::default();
    let io = |e: std::io::Error| e.to_string();
    if named && format == Format::Text {
        write!(out, "{}: ", path.display()).map_err(io)?;
    }
    loop {
        let chunk = source.read().map_err(|e| e.to_string())?;
        let done = chunk.is_none();
        let segments = match chunk {
            Some(c) => t.push(&c),
            None => t.finish(),
        };
        for s in segments {
            match format {
                Format::Text => {
                    let sep = if all.segments.is_empty() { "" } else { " " };
                    write!(out, "{sep}{}", s.text()).and_then(|_| out.flush()).map_err(io)?;
                }
                Format::Srt => srt(out, all.segments.len() + 1, &s).map_err(io)?,
                Format::Json => {}
            }
            all.segments.push(s);
        }
        if done {
            break;
        }
    }
    all.duration = t.duration();
    match format {
        Format::Text => writeln!(out).map_err(io)?,
        Format::Json => {
            let segments: Vec<String> = all.segments.iter().map(json_segment).collect();
            writeln!(out, "{{\"file\":{},\"duration\":{:.2},\"text\":{},\"segments\":[{}]}}", json(&path.to_string_lossy()), all.duration, json(&all.text()), segments.join(",")).map_err(io)?;
        }
        Format::Srt => {}
    }
    Ok(all)
}

fn live(asr: &Asr, args: &Args) -> std::io::Result<bool> {
    let fail = |e: crate::Error| std::io::Error::other(e.to_string());
    let mut mic = None;
    let mut source = if args.mic {
        let mut child = Command::new("arecord")
            .args(["-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| std::io::Error::other(format!("--mic needs arecord (alsa-utils): {e}; or pipe PCM into --stream")))?;
        let pipe = child.stdout.take().expect("piped");
        mic = Some(child);
        eprintln!("listening (Ctrl-C to stop)");
        Source::raw(pipe, Encoding::S16, 16_000).map_err(fail)?
    } else {
        Source::raw(std::io::stdin(), Encoding::S16, args.rate).map_err(fail)?
    };
    let mut stream = asr.stream_with(StreamConfig::default()).map_err(fail)?;
    let mut out = std::io::stdout().lock();
    // partial text is redrawn in place on a terminal; piped output gets final sentences only
    let tty = out.is_terminal() && args.format == Format::Text;
    let mut n = 0;
    let start = std::time::Instant::now();
    let mut samples = 0usize;
    loop {
        let chunk = source.read().map_err(fail)?;
        let done = chunk.is_none();
        let events = match chunk {
            Some(c) => {
                samples += c.len();
                stream.push(&c)
            }
            None => stream.finish(),
        };
        for e in events {
            match e {
                Event::Partial(s) => {
                    if tty {
                        // the last line's worth of the open sentence
                        let text = s.text();
                        let skip = text.chars().count().saturating_sub(columns().saturating_sub(1));
                        write!(out, "\r\x1b[2K\x1b[2m{}\x1b[0m", text.chars().skip(skip).collect::<String>())?;
                    } else if args.format == Format::Json {
                        writeln!(out, "{{\"type\":\"partial\",\"text\":{}}}", json(&s.text()))?;
                    }
                }
                Event::Final(s) => {
                    n += 1;
                    match args.format {
                        Format::Text => writeln!(out, "{}{}", if tty { "\r\x1b[2K" } else { "" }, s.text())?,
                        Format::Srt => srt(&mut out, n, &s)?,
                        Format::Json => writeln!(out, "{{\"type\":\"final\",\"segment\":{}}}", json_segment(&s))?,
                    }
                }
            }
        }
        out.flush()?;
        if done {
            break;
        }
    }
    if args.stats {
        eprintln!("{:.1} s of audio in {:.2} s", samples as f32 / 16_000.0, start.elapsed().as_secs_f32());
    }
    if let Some(mut c) = mic {
        let _ = c.kill();
        let _ = c.wait();
    }
    Ok(true)
}

fn columns() -> usize {
    std::env::var("COLUMNS").ok().and_then(|v| v.parse().ok()).unwrap_or(80)
}

fn srt(out: &mut impl Write, n: usize, s: &Segment) -> std::io::Result<()> {
    let time = |t: f32| {
        let ms = (t.max(0.0) * 1000.0).round() as u64;
        format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
    };
    writeln!(out, "{n}\n{} --> {}\n{}\n", time(s.start()), time(s.end()), s.text())
}

/// A JSON string.
fn json(s: &str) -> String {
    let mut o = String::from('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn json_segment(s: &Segment) -> String {
    let words: Vec<String> =
        s.words.iter().map(|w| format!("{{\"text\":{},\"start\":{:.2},\"end\":{:.2}}}", json(&w.text), w.start, w.end)).collect();
    format!("{{\"start\":{:.2},\"end\":{:.2},\"text\":{},\"words\":[{}]}}", s.start(), s.end(), json(&s.text()), words.join(","))
}
