import re
from typing import ClassVar

class NGram:
    N_GRAM: int
    NORMALIZED_VI_CHARS: ClassVar[list[str]]
    TO_NORMALIZE_VI_CHARS: ClassVar[str]
    DMARK_CLASS: ClassVar[str]
    ALPHABET_WITH_DMARK: ClassVar[re.Pattern[str]]

    grams: str
    capitalword: bool
    def __init__(self) -> None: ...
    def add_char(self, ch: str) -> None: ...
    def get(self, n: int) -> str | None: ...
    @classmethod
    def normalize(cls, ch: str) -> str: ...
    @classmethod
    def normalize_vi(cls, text: str) -> str: ...
