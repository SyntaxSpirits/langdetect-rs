from collections.abc import Sequence
from typing import Literal, final

__all__ = [
    "__version__",
    "Factory",
    "SeedState",
    "builtin_files",
    "clean",
    "normalize_char",
    "prepare",
    "unicode_tables",
    "vietnamese_tables",
]

__version__: str

@final
class SeedState:
    def __new__(cls, state: Sequence[int]) -> SeedState: ...

@final
class Factory:
    def __new__(cls, neumaier: bool, unidata_version: str) -> Factory: ...
    @staticmethod
    def _from_bytes(data: bytes) -> Factory: ...
    def load_builtin(self, files: Sequence[str], langsize: int) -> None: ...
    def add_profile(
        self,
        name: str,
        freq: dict[str, int] | dict[str, float],
        n_words: Sequence[float],
        index: int,
        langsize: int,
    ) -> None: ...
    def langs(self) -> list[str]: ...
    def detect(self, text: str, seed: SeedState | None = None) -> str | None: ...
    def detect_langs(
        self, text: str, seed: SeedState | None = None
    ) -> list[tuple[str, float]] | None: ...
    def detect_batch(
        self, texts: Sequence[str], seed: SeedState | None = None
    ) -> list[str | None]: ...
    def detect_langs_batch(
        self, texts: Sequence[str], seed: SeedState | None = None
    ) -> list[list[tuple[str, float]] | None]: ...
    def detect_block(
        self,
        text: str,
        alpha: float,
        n_trial: int,
        prior_map: Sequence[float] | None,
        seed: SeedState | None = None,
    ) -> tuple[list[float] | None, Literal["features"] | Exception | None]: ...

def prepare(text: str, max_text_length: int, substitute: bool = True) -> str: ...
def clean(text: str) -> str | None: ...
def normalize_char(ch: str) -> str: ...
def vietnamese_tables() -> tuple[str, str, list[str]]: ...
def builtin_files() -> list[str]: ...
def unicode_tables(unidata_version: str) -> str: ...
