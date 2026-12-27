import re
from collections.abc import Mapping
from typing import ClassVar

from typing_extensions import TypeAlias

from .detector_factory import DetectorFactory
from .lang_detect_exception import ErrorCode as ErrorCode
from .lang_detect_exception import LangDetectException as LangDetectException
from .language import Language as Language
from .utils.ngram import NGram as NGram

_Seed: TypeAlias = int | float | str | bytes | bytearray | None

URL_RE: re.Pattern[str]
MAIL_RE: re.Pattern[str]

class Detector:
    ALPHA_DEFAULT: ClassVar[float]
    ALPHA_WIDTH: ClassVar[float]
    ITERATION_LIMIT: ClassVar[int]
    PROB_THRESHOLD: float
    CONV_THRESHOLD: ClassVar[float]
    BASE_FREQ: ClassVar[int]
    UNKNOWN_LANG: str
    URL_RE: re.Pattern[str]
    MAIL_RE: re.Pattern[str]

    langlist: list[str]
    seed: _Seed
    text: str
    langprob: list[float] | None
    alpha: float
    n_trial: int
    max_text_length: int
    prior_map: list[float] | None
    verbose: bool

    def __init__(self, factory: DetectorFactory) -> None: ...
    def set_verbose(self) -> None: ...
    def set_alpha(self, alpha: float) -> None: ...
    def set_prior_map(self, prior_map: Mapping[str, float]) -> None: ...
    def set_max_text_length(self, max_text_length: int) -> None: ...
    def append(self, text: str) -> None: ...
    def cleaning_text(self) -> None: ...
    def detect(self) -> str: ...
    def get_probabilities(self) -> list[Language]: ...
