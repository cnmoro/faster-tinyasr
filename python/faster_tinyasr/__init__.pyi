import os
from typing import Any, Iterator, List, Optional, Union

Audio = Union[str, "os.PathLike[str]", bytes, bytearray, memoryview, Any]  # Any: a numpy array

class Word:
    text: str
    start: float
    end: float

class Segment:
    text: str
    start: float
    end: float
    words: List[Word]

class Transcript:
    text: str
    duration: float
    segments: List[Segment]

class Event:
    type: str  # "partial" or "final"
    is_final: bool
    text: str
    start: float
    end: float
    words: List[Word]

class SegmentIterator(Iterator[Segment]):
    def __iter__(self) -> "SegmentIterator": ...
    def __next__(self) -> Segment: ...

class Stream:
    def feed(self, audio: Union[bytes, bytearray, memoryview, Any]) -> List[Event]:
        """bytes: 16-bit little-endian mono PCM. numpy: float32 / float64 in [-1, 1] or int16, mono."""
    def finish(self) -> List[Event]: ...

class Recognizer:
    lang: str
    def __init__(self, lang: str, *, beam: int = 4, threads: int = 0) -> None:
        """lang: "en" or "pt". threads=0 picks a number for this machine."""
    def transcribe(self, audio: Audio, sample_rate: Optional[int] = None) -> Transcript:
        """A path, the bytes of an audio file, or samples (numpy; 16 kHz unless sample_rate says otherwise).
        bytes with a sample_rate are raw 16-bit mono PCM."""
    def segments(self, audio: Audio, sample_rate: Optional[int] = None) -> SegmentIterator:
        """Like transcribe, but yields each segment as soon as it is recognized."""
    def stream(self, sample_rate: int = 16000, refine_every: float = 4.0) -> Stream: ...
