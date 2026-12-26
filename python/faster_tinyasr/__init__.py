"""English / Portuguese speech-to-text with the model built in.

    from faster_tinyasr import Recognizer

    asr = Recognizer("pt")
    print(asr.transcribe("audio.wav").text)

    stream = asr.stream(sample_rate=16000)
    for chunk in microphone_chunks():          # bytes (s16le) or a numpy array
        for event in stream.feed(chunk):
            print(event.type, event.text)
    stream.finish()
"""

from ._faster_tinyasr import (
    Event,
    Recognizer,
    Segment,
    SegmentIterator,
    Stream,
    Transcript,
    Word,
)

__all__ = ["Event", "Recognizer", "Segment", "SegmentIterator", "Stream", "Transcript", "Word"]
