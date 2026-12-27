import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import ClassVar

from .ngram import NGram as NGram

class LangProfile:
    MINIMUM_FREQ: int
    LESS_FREQ_RATIO: int
    ROMAN_CHAR_RE: ClassVar[re.Pattern[str]]
    ROMAN_SUBSTR_RE: ClassVar[re.Pattern[str]]

    freq: defaultdict[str, float]
    name: str | None
    n_words: list[int] | list[float]
    def __init__(
        self,
        name: str | None = None,
        freq: Mapping[str, float] | Iterable[tuple[str, float]] | None = None,
        n_words: list[int] | list[float] | None = None,
    ) -> None: ...
    def add(self, gram: str | None) -> None: ...
    def omit_less_freq(self) -> None: ...
    def update(self, text: str | None) -> None: ...
