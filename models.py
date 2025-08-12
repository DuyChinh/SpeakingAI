from typing import List
from dataclasses import dataclass
from pydantic import BaseModel


@dataclass
class SegmentWord:
    word: str
    start: float
    end: float


@dataclass
class ASRResult:
    text: str
    duration: float
    words: List[SegmentWord]


class Features(BaseModel):
    duration: float
    num_words: int
    unique_words: int
    type_token_ratio: float
    wpm: float
    avg_pause: float
    long_pause_ratio: float
    fillers: int


class Score(BaseModel):
    fc: float
    lr: float
    gra: float
    pron: float
    overall: float
    feedback: str


class ScoreResponse(BaseModel):
    transcript: str
    features: Features
    score: Score
