from . import utils as utils
from .detector import Detector as Detector
from .detector_factory import PROFILES_DIRECTORY as PROFILES_DIRECTORY
from .detector_factory import DetectorFactory as DetectorFactory
from .detector_factory import detect as detect
from .detector_factory import detect_batch as detect_batch
from .detector_factory import detect_langs as detect_langs
from .detector_factory import detect_langs_batch as detect_langs_batch
from .lang_detect_exception import ErrorCode as ErrorCode
from .lang_detect_exception import LangDetectException as LangDetectException
from .language import Language as Language

__all__ = [
    "PROFILES_DIRECTORY",
    "Detector",
    "DetectorFactory",
    "ErrorCode",
    "LangDetectException",
    "Language",
    "__version__",
    "detect",
    "detect_batch",
    "detect_langs",
    "detect_langs_batch",
    "install",
]

__version__: str

def install() -> None: ...
