"""Live captions from the microphone: pip install sounddevice; python examples/microphone.py pt"""

import queue
import shutil
import sys

import sounddevice as sd

from faster_tinyasr import Recognizer

stream = Recognizer(sys.argv[1] if len(sys.argv) > 1 else "en").stream(sample_rate=16000)
blocks: "queue.Queue[bytes]" = queue.Queue()


def show(events):
    for event in events:
        if event.is_final:
            print(f"\r\x1b[2K{event.text}", flush=True)
        else:
            # the last line's worth of the sentence being spoken
            width = shutil.get_terminal_size().columns - 1
            print(f"\r\x1b[2K\x1b[2m{event.text[-width:]}\x1b[0m", end="", flush=True)


with sd.RawInputStream(
    samplerate=16000, channels=1, dtype="int16", blocksize=1600, callback=lambda data, *_: blocks.put(bytes(data))
):
    print("listening (Ctrl-C to stop)")
    try:
        while True:
            show(stream.feed(blocks.get()))
    except KeyboardInterrupt:
        show(stream.finish())
