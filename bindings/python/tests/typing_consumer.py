# pyright: strict
"""Code that uses langdetect_rs as callers do. CI type-checks it with mypy --strict and pyright
in strict mode against the stubs, and runs it."""

from __future__ import annotations

from pathlib import Path

import langdetect_rs as ld
from langdetect_rs import DetectorFactory, ErrorCode, LangDetectException, Language
from langdetect_rs.detector import Language as DetectorLanguage
from langdetect_rs.detector_factory import Detector, LangProfile
from langdetect_rs.detector_factory import ErrorCode as FactoryErrorCode
from langdetect_rs.utils.lang_profile import NGram


def codes(text: str) -> list[str]:
    return [r.lang for r in ld.detect_langs(text)]


def batch_codes(texts: list[str]) -> list[list[str] | None]:
    return [None if r is None else [x.lang for x in r] for r in ld.detect_langs_batch(texts)]


def tops(texts: list[str]) -> list[str | None]:
    return ld.detect_batch(iter(texts))


def configured(factory: DetectorFactory) -> str:
    d: Detector = factory.create(alpha=0.5)
    d.PROB_THRESHOLD = 2.0
    d.UNKNOWN_LANG = "zz"
    d.set_prior_map({"en": 0.5, "de": 0.5})
    d.append("hello world")
    probabilities: list[Language] = d.get_probabilities()
    return d.detect() if probabilities else d.UNKNOWN_LANG


def profiles() -> list[list[str]]:
    builtin = DetectorFactory()
    builtin.load_profile(Path(ld.PROFILES_DIRECTORY))
    jsons: dict[str, str | bytes] = {
        "x": b'{"name": "x", "freq": {"a": 1}, "n_words": [1, 0, 0]}',
        "y": '{"name": "y", "freq": {"b": 1}, "n_words": [1, 0, 0]}',
    }
    from_json = DetectorFactory()
    from_json.load_json_profile(jsons.values())
    custom = DetectorFactory()
    custom.add_profile(LangProfile("y", {"a": 2.5}, [10, 0, 0]), 0, 2)
    custom.add_profile(LangProfile("z", [("b", 2)], [10, 0, 0]), 1, 2)
    custom.set_seed("seed")
    return [f.get_lang_list() for f in (builtin, from_json, custom)]


def errors(text: str) -> int:
    try:
        return len(ld.detect(text))
    except LangDetectException as e:
        code: int = e.get_code()
        return code if code != ErrorCode.CantDetectError else FactoryErrorCode.NoTextError


def modules() -> tuple[type[LangProfile], type[NGram], type[DetectorLanguage], str]:
    return ld.utils.lang_profile.LangProfile, ld.utils.ngram.NGram, Language, ld.__version__


if __name__ == "__main__":
    ld.DetectorFactory.seed = 0
    assert codes("Guten Morgen, wie geht es dir heute?") == ["de"]
    assert tops(["Bonjour tout le monde", "1234"]) == ["fr", None]
    assert batch_codes(["Bonjour tout le monde", "1234"]) == [["fr"], None]
    factory = DetectorFactory()
    factory.load_profile(ld.PROFILES_DIRECTORY)
    factory.set_seed(0)
    assert configured(factory) == "zz"
    assert errors("1234") == ErrorCode.CantDetectError or errors("1234") == 0
    lists = profiles()
    assert len(lists[0]) == 55 and lists[1:] == [["x", "y"], ["y", "z"]], lists
    assert modules()[3] == ld.__version__
    print("ok")
