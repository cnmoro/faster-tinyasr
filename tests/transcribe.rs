//! The baked model on real speech, through every way in.

use faster_tinyasr::audio::{Resampler, Source};
use faster_tinyasr::{Asr, Event, Lang, Segment, Stream};

const EN: &str = "through the night between 150 and 200 copies were made now known as dunlap broadsides";
const PT: &str = "muitas pessoas não pensam neles como dinossauros porque têm penas e podem voar";

fn path(name: &str) -> String {
    format!("{}/tests/data/{name}.wav", env!("CARGO_MANIFEST_DIR"))
}

fn pcm(name: &str) -> Vec<f32> {
    let mut source = Source::file(path(name).as_ref()).unwrap();
    let mut x = Vec::new();
    while let Some(block) = source.read().unwrap() {
        x.extend(block);
    }
    x
}

fn words(s: &str) -> Vec<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect()
}

/// At least 80% of the reference's words, and not much more than it has.
#[track_caller]
fn assert_close(got: &str, want: &str) {
    let (got_w, want_w) = (words(got), words(want));
    let hits = want_w.iter().filter(|w| got_w.contains(w)).count();
    assert!(hits * 10 >= want_w.len() * 8 && got_w.len() <= want_w.len() + 3, "got {got:?}, want {want:?}");
}

fn finals(events: &[Event]) -> String {
    let text: Vec<String> = events.iter().filter_map(|e| if let Event::Final(s) = e { Some(s.text()) } else { None }).collect();
    text.join(" ")
}

fn run(mut stream: Stream, audio: &[f32], chunk: usize) -> Vec<Event> {
    let mut events: Vec<Event> = audio.chunks(chunk).flat_map(|c| stream.push(c)).collect();
    events.extend(stream.finish());
    assert!(stream.push(audio).is_empty() && stream.finish().is_empty(), "a finished stream stays silent");
    events
}

#[test]
fn file_bytes_and_samples_agree() {
    for (lang, name, want) in [(Lang::En, "en", EN), (Lang::Pt, "pt", PT)] {
        let asr = Asr::new(lang);
        let file = asr.transcribe_file(path(name)).unwrap();
        assert_close(&file.text(), want);
        assert_eq!(asr.transcribe_bytes(&std::fs::read(path(name)).unwrap()).unwrap().text(), file.text());
        assert_eq!(asr.transcribe(&pcm(name)).text(), file.text());
        assert_eq!(asr.clone().with_threads(4).transcribe(&pcm(name)).text(), file.text(), "threads change nothing");
        // word times are in order and inside the recording
        let mut last = 0.0;
        for w in file.words() {
            assert!(w.start >= last && w.end >= w.start && w.end <= file.duration, "{w:?}");
            last = w.start;
        }
    }
}

#[test]
fn live_stream() {
    for (lang, name, want) in [(Lang::En, "en", EN), (Lang::Pt, "pt", PT)] {
        let asr = Asr::new(lang);
        let audio = pcm(name);
        let events = run(asr.stream(), &audio, 1600);
        assert!(events.iter().any(|e| matches!(e, Event::Partial(s) if !s.words.is_empty())), "no partial text");
        assert_close(&finals(&events), want);
        // the result does not depend on how the audio is cut into pushes
        assert_eq!(finals(&run(asr.stream(), &audio, 333)), finals(&events));
    }
}

#[test]
fn other_sample_rates() {
    let audio = pcm("en");
    // 16 kHz up to 48 kHz and back through the recognizer's resampler
    let up: Vec<f32> = audio.windows(2).flat_map(|w| [w[0], w[0] + (w[1] - w[0]) / 3.0, w[0] + (w[1] - w[0]) * 2.0 / 3.0]).collect();
    let asr = Asr::new(Lang::En);
    assert_close(&asr.transcribe_at(&up, 48_000).unwrap().text(), EN);
    assert_close(&asr.transcribe(&Resampler::whole(&up, 48_000).unwrap()).text(), EN);
}

#[test]
fn long_audio_is_split_into_sentences() {
    let mut audio = Vec::new();
    for _ in 0..8 {
        audio.extend(pcm("en"));
        audio.extend(vec![0.0; 16_000]);
    }
    let asr = Asr::new(Lang::En);
    let mut t = asr.transcriber();
    let mut segments: Vec<Segment> = audio.chunks(16_000).flat_map(|c| t.push(c)).collect();
    assert!(!segments.is_empty(), "segments come out before the end");
    segments.extend(t.finish());
    assert!(segments.len() >= 4);
    let text: Vec<String> = segments.iter().map(Segment::text).collect();
    assert_close(&text.join(" "), &[EN; 8].join(" "));
}

#[test]
fn silence_and_nothing() {
    let asr = Asr::new(Lang::En);
    assert_eq!(asr.transcribe(&[]).text(), "");
    assert_eq!(asr.transcribe(&[0.0; 100]).text(), "");
    assert_eq!(asr.transcribe(&vec![0.0; 160_000]).text(), "");
    assert_eq!(finals(&run(asr.stream(), &vec![0.0; 160_000], 1600)), "");
    assert!(asr.transcribe_bytes(b"").is_err());
}
