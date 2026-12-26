"""Checks an installed faster-tinyasr wheel: python tools/test_wheel.py <directory of the repository>"""

import io
import pathlib
import subprocess
import sys
import sysconfig
import wave

from faster_tinyasr import Recognizer

root = pathlib.Path(sys.argv[1])
WANT = {
    "en": "through the night between 150 and 200 copies were made now known as dunlap broadsides",
    "pt": "muitas pessoas não pensam neles como dinossauros porque penas e podem voar",
}


def close(got, lang):
    words = "".join(c if c.isalnum() else " " for c in got.lower()).split()
    hits = sum(w in words for w in WANT[lang].split())
    assert hits >= 0.8 * len(WANT[lang].split()), f"{lang}: {got!r}"


ftasr = pathlib.Path(sysconfig.get_path("scripts")) / ("ftasr.exe" if sys.platform == "win32" else "ftasr")


def run(*args, **kwargs):
    return subprocess.run(args, capture_output=True, **kwargs)


for lang in ("en", "pt"):
    path = root / "tests" / "data" / f"{lang}.wav"
    asr = Recognizer(lang)
    close(asr.transcribe(path).text, lang)
    close(asr.transcribe(path.read_bytes()).text, lang)
    with wave.open(str(path)) as w:
        pcm = w.readframes(w.getnframes())
    stream = asr.stream()
    events = [e for i in range(0, len(pcm), 3200) for e in stream.feed(pcm[i : i + 3200])] + stream.finish()
    close(" ".join(e.text for e in events if e.is_final), lang)
    out = run(str(ftasr), "-l", lang, str(path), check=True).stdout.decode("utf-8")
    close(out, lang)
    out = run(str(ftasr), "-l", lang, "--stream", input=pcm, check=True).stdout.decode("utf-8")
    close(out, lang)
    print(lang, "ok:", out.strip())

assert run(str(ftasr), "--help").returncode == 0
assert run(str(ftasr), "-l", "xx", "a.wav").returncode == 2
assert run(sys.executable, "-m", "faster_tinyasr", "-l", "en", "missing.wav").returncode == 1
print("wheel ok")
