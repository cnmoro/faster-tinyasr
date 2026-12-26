//! cargo run --release --example transcribe -- pt tests/data/pt.wav

use faster_tinyasr::{Asr, Error, Lang};

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [lang, path] = args.as_slice() else {
        eprintln!("usage: transcribe <en|pt> <audio file>");
        std::process::exit(2);
    };
    let lang: Lang = lang.parse()?;
    for segment in Asr::new(lang).transcribe_file(path)?.segments {
        println!("[{:6.2} - {:6.2}] {}", segment.start(), segment.end(), segment.text());
    }
    Ok(())
}
