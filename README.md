# faster-tinyasr

Speech to text for **English** or **Portuguese**, on the CPU, with the model built into the library. No model
downloads, no runtime dependencies, no network. Use it from Rust, Python or the command line, on files, bytes or
live audio.

It is a cut-down, reworked version of [TinyASR](https://github.com/dkaraush/tinyasr) by dkaraush (Zipformer2
transducer, INT4 weights, Silero VAD), kept to two languages.

- Ready in **~2 ms**: the weights are read straight out of the binary, nothing is unpacked or copied.
- **~60 MB** of memory to transcribe a short clip, all included. About 45 MB of that is the model, mapped from the
  binary and shared between processes.
- **34-42x faster than real time** on one core, 80-94x with four threads.
- Live transcription at **10x real time** on one core, with punctuation, capitals and word timestamps.

## Install

```sh
pip install faster-tinyasr
```

Prebuilt wheels with the models inside, for Python 3.9 and later. No compiler, numpy or model download needed.

| System | Architectures |
|---|---|
| Linux, glibc 2.17+ and musl (Alpine) | x86-64, ARM64 |
| macOS | Apple Silicon (11+), Intel (10.12+) |
| Windows | x86-64 |

## Python

```python
from faster_tinyasr import Recognizer

asr = Recognizer("pt")                       # or "en"

result = asr.transcribe("audio.wav")         # path, bytes, or a numpy array
print(result.text)
for s in result.segments:
    print(f"{s.start:.2f}-{s.end:.2f} {s.text}")

for segment in asr.segments("podcast.mp3"):  # one sentence at a time, as they are recognized
    print(segment.text)

stream = asr.stream(sample_rate=16000)
for chunk in audio_chunks():                 # s16le bytes, or numpy float32 / int16
    for event in stream.feed(chunk):
        print(event.type, event.text)        # "partial" (may still change) or "final"
stream.finish()
```

Samples are taken to be 16 kHz mono unless you pass `sample_rate`. The GIL is released while recognizing, so Python
threads transcribe in parallel.
[`examples/microphone.py`](https://github.com/cnmoro/faster-tinyasr/blob/main/examples/microphone.py) captions a
microphone.

## Command line

The package installs the `ftasr` command. Without Python: `cargo install --git https://github.com/cnmoro/faster-tinyasr`.

```sh
ftasr -l pt entrevista.wav                  # text
ftasr -l en talk.mp3 --format srt > talk.srt
ftasr -l en *.wav --format json             # words with times (the shell expands *: not in Windows cmd)
ftasr -l pt --mic                           # live captions (Linux, needs arecord)

# live, from anything that can write raw 16-bit mono PCM
ffmpeg -loglevel error -i rtsp://camera/audio -f s16le -ar 16000 -ac 1 - | ftasr -l pt --stream
```

## Rust

```toml
[dependencies]
faster-tinyasr = { git = "https://github.com/cnmoro/faster-tinyasr" }
```

```rust
use faster_tinyasr::{Asr, Event, Lang};

let asr = Asr::new(Lang::En).with_threads(4);    // default: 1 thread

let text = asr.transcribe_file("audio.wav")?.text();
let same = asr.transcribe_bytes(&std::fs::read("audio.wav")?)?;
let from_samples = asr.transcribe(&pcm);         // 16 kHz mono f32

let mut stream = asr.stream();
for chunk in microphone {
    for event in stream.push(&chunk) {
        match event {
            Event::Partial(words) => show(words.text()),
            Event::Final(sentence) => keep(sentence),
        }
    }
}
stream.finish();
```

`Asr` is cheap to clone, and every clone and stream shares the one model. `asr.transcriber()` takes a recording of
any length piece by piece.

## Audio formats

WAV (8 to 32-bit PCM, float, A-law, mu-law; any sample rate and channel count) is read natively. Anything else (mp3,
ogg/opus, m4a, flac, video files) goes through the `ffmpeg` program, if it is installed. M4A/MP4 given as bytes is
written to a private temporary file first, because ffmpeg needs to seek in it.

## Benchmarks

AMD Ryzen 7 3700X, 50 English and 50 Portuguese clips from the FLEURS test set (8 and 11 minutes), beam 4, the
machine not idle (load ~3). "TinyASR" is upstream at commit 39021c5 with its four-language model.

| | TinyASR | faster-tinyasr |
|---|---|---|
| Model load | 200 ms | 1.5 ms |
| Files, 1 thread, EN / PT | 40x / 34x | 41x / 34x |
| Files, 4 threads, EN / PT | 94x / 78x | 94x / 80x |
| Live, 1 thread, EN / PT | 2.6x / 2.5x | 10.0x / 9.2x |
| Live, time per 100 ms push, p95 | 195 / 199 ms | 36 / 54 ms |
| Live, 4 threads, EN / PT | | 17x / 16x |
| Word error rate, files, EN / PT | 8.69% / 6.39% | 8.69% / 6.39% |
| Word error rate, live, EN / PT | 9.44% / 6.87% | 8.88% / 6.79% |

"x" is seconds of audio per second of computation. File speed is that of upstream's kernels, which are reused here.
The differences are in loading and in live recognition:

- the open sentence is decoded again every 4 s of uninterrupted speech instead of every 0.32 s (and still at every
  pause), with greedy search until it is final (`StreamConfig::refine_every`);
- the encoder sleeps during silence, so an always-on microphone costs little: an hour of silence takes under 4 s of
  CPU, and memory stays flat.

A live push is usually well under 1 ms of work. It takes longer when a pause or the refresh of a long sentence
triggers a decode: up to about 1 s on one thread and 0.3 s on four, in the longest sentences tested.

Memory, measured on Linux: loading the model allocates 0.2 MB; transcribing or streaming uses 25-45 MB of heap on top
of the model's ~45 MB of file-backed pages.

The same clips on an **Apple M4**:

| | English | Portuguese |
|---|---|---|
| Files, 1 / 4 threads | 105x / 226x | 84x / 192x |
| Live, 1 / 4 threads | 26x / 46x | 24x / 43x |
| Live, time per 100 ms push, p95, 1 thread | 13 ms | 22 ms |
| Word error rate, files / live | 8.79% / 8.88% | 6.16% / 6.71% |

## How the model is baked

[`models/tinyasr-en-pt.bin`](https://github.com/cnmoro/faster-tinyasr/tree/main/models) (43 MB) holds TinyASR's `en-es-it-pt` model without the Spanish and Italian
tokens, plus Silero VAD, with every weight already in the layout the kernels use. The library includes it as
read-only data. To rebuild it from upstream's files:

```sh
tools/bake.sh
```

## Limits

- You say which language is spoken; it is not detected, and audio in another language gives nonsense.
- The model expects wideband speech: 8 kHz telephone audio works, with more mistakes.
- No diarization, translation or custom vocabulary.
- 64-bit only. On x86-64 the SSE, AVX2, AVX-512 or VNNI code is picked at run time, on ARM NEON, dot product or
  i8mm.

## Building the wheels

[`tools/build-wheels.sh`](https://github.com/cnmoro/faster-tinyasr/blob/main/tools/build-wheels.sh) builds all of
them from the committed source: Linux with zig, macOS and Windows on machines reached over ssh.

## License

**GPL-3.0-or-later**, as TinyASR, from which the engine and the model weights derive. A program that links this
library and is distributed has to be GPL-compatible. Silero VAD is MIT-licensed. See [NOTICE](https://github.com/cnmoro/faster-tinyasr/blob/main/NOTICE).
