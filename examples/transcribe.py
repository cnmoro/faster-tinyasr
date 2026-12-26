"""python examples/transcribe.py pt audio.wav [more files]"""

import sys

from faster_tinyasr import Recognizer

lang, *paths = sys.argv[1:]
asr = Recognizer(lang)
for path in paths:
    for segment in asr.segments(path):
        print(f"[{segment.start:6.2f} - {segment.end:6.2f}] {segment.text}", flush=True)
