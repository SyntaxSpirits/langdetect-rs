"""Corner cases where langdetect's behaviour is unusual; each scenario runs on both packages."""

import os
import pickle
import subprocess
import sys
import textwrap

import langdetect
import pytest
from langdetect.utils.lang_profile import LangProfile as OriginalProfile

import langdetect_rs
from langdetect_rs.utils.lang_profile import LangProfile

MODULES = [
    (langdetect, OriginalProfile),
    (langdetect_rs, LangProfile),
]


def run(scenario):
    """Outcome of scenario(module, LangProfile): its result or the exception type and text."""
    out = []
    for module, profile_class in MODULES:
        try:
            out.append(("ok", scenario(module, profile_class)))
        except Exception as e:
            out.append((type(e).__name__, str(e), getattr(e, "code", None)))
    return out


def same(scenario):
    original, ours = run(scenario)
    assert ours == original
    return original


def probs(detector):
    return [(x.lang, x.prob) for x in detector.get_probabilities()]


def two_langs(m, profile, first=("x", 9), second=("y", 1), char="a"):
    f = m.DetectorFactory()
    f.set_seed(0)
    for name, count in (first, second):
        f.add_profile(profile(name, {char: count}, [10, 0, 0]), len(f.langlist), 2)
    return f


def test_clear_keeps_existing_detectors():
    def scenario(m, profile):
        f = two_langs(m, profile)
        d = f.create()
        d.append("a")
        f.clear()
        return d.detect(), f.get_lang_list()

    assert same(scenario)[1] == ("x", [])


@pytest.mark.parametrize("order", [(1, 0), (0, 0), (1, 1)])
def test_add_profile_honours_index(order):
    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        f.add_profile(profile("x", {"a": 9}, [10, 0, 0]), order[0], 2)
        f.add_profile(profile("y", {"a": 1}, [10, 0, 0]), order[1], 2)
        d = f.create()
        d.append("a")
        return probs(d), d.langprob

    same(scenario)


@pytest.mark.parametrize(("index", "langsize"), [(2, 2), (0, 1), (5, 10), (0, 0)])
def test_add_profile_index_out_of_range(index, langsize):
    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        try:
            f.add_profile(profile("x", {"a": 1, "b": 2}, [10, 0, 0]), index, langsize)
        except Exception as e:
            error = (type(e).__name__, str(e))
        else:
            error = None
        f.add_profile(profile("y", {"a": 3}, [10, 0, 0]), 1, 2)
        d = f.create()
        d.append("a b")
        try:
            result = probs(d)
        except Exception as e:
            result = (type(e).__name__, str(e))
        return error, f.get_lang_list(), result, d.langprob

    same(scenario)


def test_profiles_loaded_into_a_non_empty_factory():
    one = '{"freq":{"A":3,"B":6,"AB":2},"n_words":[12,3,4],"name":"one"}'
    two = '{"freq":{"A":6,"B":3,"AA":3},"n_words":[12,5,3],"name":"two"}'

    def scenario(m, profile):
        f = m.DetectorFactory()
        f.load_profile(m.PROFILES_DIRECTORY if m is langdetect else langdetect.PROFILES_DIRECTORY)
        f.load_json_profile([one, two])
        f.set_seed(3)
        out = []
        for text in ("AB AB BA", "Guten Morgen", "Ceci est une phrase"):
            d = f.create()
            d.append(text)
            out.append(probs(d))
        return f.get_lang_list(), out

    same(scenario)


# Lone surrogates travel as U+10F800-U+10FFFF, so mixing the two kinds is a documented limit.
@pytest.mark.parametrize("char", ["￿", "\ud800", "\udfff", "\U0010f7ff"])
def test_unusual_characters_in_custom_profiles(char):
    def scenario(m, profile):
        f = two_langs(m, profile, char=char)
        out = []
        for text in ["\ud800", "￿", "a\udfff", "\U0010f7ff", "𐏿 x"]:
            d = f.create()
            d.append(text)
            try:
                out.append((probs(d), d.text))
            except Exception as e:
                out.append((type(e).__name__, str(e), d.text))
        return out

    same(scenario)


def test_state_after_zero_division():
    def scenario(m, profile):
        m.detector_factory.init_factory()
        d = m.detector_factory._factory.create()
        d.seed = 0
        d.append("a")
        with pytest.raises(m.LangDetectException):
            d.set_prior_map({})
        first = run_once(d.detect)
        return first, run_once(d.detect), d.langprob

    same(scenario)


def run_once(fn):
    try:
        return fn()
    except Exception as e:
        return type(e).__name__, str(e)


@pytest.mark.parametrize(
    "setup",
    [
        lambda d: setattr(d, "prior_map", []),
        lambda d: (setattr(d, "prior_map", []), setattr(d, "n_trial", 0)),
        lambda d: setattr(d, "prior_map", [1.0] * 56),
        lambda d: setattr(d, "prior_map", [1.0] * 54),
        lambda d: setattr(d, "prior_map", [0] * 55),
        lambda d: setattr(d, "max_text_length", 2**100),
        lambda d: setattr(d, "max_text_length", 10000.0),
        lambda d: setattr(d, "max_text_length", 3.0),
        lambda d: setattr(d, "max_text_length", -(2**100)),
        lambda d: setattr(d, "n_trial", -(2**100)),
        lambda d: setattr(d, "n_trial", 2.0),
        lambda d: setattr(d, "n_trial", True),
        lambda d: setattr(d, "seed", [1]),
        lambda d: setattr(d, "URL_RE", __import__("re").compile("hello")),
        lambda d: setattr(d, "MAIL_RE", __import__("re").compile("o")),
    ],
)
@pytest.mark.parametrize("text", ["hello world", "1234", ""])
def test_unusual_detector_settings(setup, text):
    def scenario(m, profile):
        m.detector_factory.init_factory()
        d = m.detector_factory._factory.create()
        d.seed = 0
        setup(d)
        try:
            d.append(text)
        except Exception as e:
            return "append", type(e).__name__, str(e)
        first = run_once(lambda: probs(d))
        return first, run_once(lambda: probs(d)), d.langprob, d.text

    same(scenario)


@pytest.mark.parametrize("value", [b"hello", None, 3, bytearray(b"x")])
def test_type_errors_match(value):
    same(lambda m, profile: m.detect(value))
    same(lambda m, profile: m.detect_langs(value))

    def detector(m, profile):
        m.detector_factory.init_factory()
        m.detector_factory._factory.create().append(value)

    same(detector)


@pytest.mark.parametrize(
    "args",
    [
        ({"a": 1}, [0, 0, 0]),
        ({"a": 1}, []),
        ({"a": 1, "bc": 2}, [1]),
        ({"a": 1, "bc": 2}, [1, 0]),
        ({"abcd": 1, "": 2}, []),
        ({"a": "x"}, [1, 1, 1]),
    ],
)
def test_direct_add_profile_errors(args):
    freq, n_words = args

    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        error = run_once(lambda: f.add_profile(profile("x", dict(freq), list(n_words)), 0, 2))
        f.add_profile(profile("y", {"a": 2, "bc": 1}, [5, 5, 5]), 1, 2)
        d = f.create()
        d.append("a bc")
        return (
            error[0] if isinstance(error, tuple) else error,
            f.get_lang_list(),
            run_once(lambda: probs(d)),
        )

    same(scenario)


def test_pickle_round_trip(seeded):
    seeded(5)
    for module in (langdetect, langdetect_rs):
        module.detector_factory.init_factory()
    factory = pickle.loads(pickle.dumps(langdetect_rs.detector_factory._factory))
    d = factory.create()
    d.append("Hej, hur mår du idag?")
    d2 = pickle.loads(pickle.dumps(d))
    expected = langdetect.detector_factory._factory.create()
    expected.append("Hej, hur mår du idag?")
    assert probs(d) == probs(expected) == probs(d2)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_batch_after_fork():
    code = textwrap.dedent(
        """
        import os, signal, langdetect_rs
        langdetect_rs.DetectorFactory.seed = 0
        assert langdetect_rs.detect_batch(["hello world"] * 8) == ["en"] * 8
        pid = os.fork()
        if pid == 0:
            signal.alarm(10)
            ok = langdetect_rs.detect_batch(["hello world"] * 8) == ["en"] * 8
            os._exit(0 if ok else 1)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0, status
        print("ok")
        """
    )
    env = dict(os.environ, RAYON_NUM_THREADS="2")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60
    )
    assert out.stdout.strip() == "ok", out.stderr


def test_partial_builtin_load_keeps_ngram_order():
    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        first = run_once(lambda: f.add_profile(profile("x", {"a": 1}, [1, 1, 1]), 0, 0))
        second = run_once(lambda: f.load_profile(m.PROFILES_DIRECTORY))
        out = []
        for text in ["n", "a", "the", "ж"]:
            d = f.create()
            d.append(text)
            out.append(run_once(lambda d=d: probs(d)))
        return first, second[0], f.get_lang_list(), out

    same(scenario)


def test_module_functions_raise_detection_errors(seeded):
    seeded(0)

    def scenario(m, profile):
        f = m.DetectorFactory()
        f.add_profile(profile("x", {"a": 1}, [1, 1, 1]), 0, 1)
        f.add_profile(profile("y", {}, [1, 1, 1]), 1, 2)
        m.detector_factory.init_factory()
        saved = m.detector_factory._factory
        m.detector_factory._factory = f
        try:
            out = [run_once(lambda: m.detect("a")), run_once(lambda: m.detect_langs("a"))]
            if m is langdetect_rs:
                out.append(run_once(lambda: m.detect_batch(["b", "a"])))
            else:
                out.append(out[0])
            return out
        finally:
            m.detector_factory._factory = saved

    same(scenario)


def test_batch_honours_patched_patterns(seeded, monkeypatch):
    import re

    seeded(0)
    texts = ["hello world", "1234", "Bonjour tout le monde"]
    for module in (langdetect, langdetect_rs):
        monkeypatch.setattr(module.detector.Detector, "URL_RE", re.compile("hello"))
    expected = []
    for text in texts:
        try:
            expected.append(langdetect.detect(text))
        except langdetect.LangDetectException:
            expected.append(None)
    assert langdetect_rs.detect_batch(texts) == expected
    assert [
        None if r is None else probs_of(r) for r in langdetect_rs.detect_langs_batch(texts)
    ] == [
        None if e is None else probs_of(langdetect.detect_langs(t)) for t, e in zip(texts, expected)
    ]


def probs_of(result):
    return [(x.lang, x.prob) for x in result]


@pytest.mark.parametrize(
    "setup",
    [
        lambda d: setattr(d, "alpha", None),
        lambda d: setattr(d, "alpha", 1),
        lambda d: setattr(d, "prior_map", ["1"] * 55),
        lambda d: setattr(d, "prior_map", [None] * 55),
        lambda d: (setattr(d, "alpha", None), setattr(d, "n_trial", 0)),
        lambda d: (setattr(d, "prior_map", [None]), setattr(d, "n_trial", 0)),
        lambda d: setattr(d, "prior_map", 5),
    ],
)
@pytest.mark.parametrize("text", ["hello world", "1234"])
def test_unusual_option_types(setup, text):
    def scenario(m, profile):
        m.detector_factory.init_factory()
        d = m.detector_factory._factory.create()
        d.seed = 0
        setup(d)
        d.append(text)
        first = run_once(lambda: probs(d))
        return first, run_once(lambda: probs(d)), d.langprob

    same(scenario)


@pytest.mark.parametrize(
    "freq",
    [{"a": __import__("decimal").Decimal("1")}, {"a": "x"}, {"a": 2.5}, {"a": True}],
)
def test_profile_count_arithmetic(freq):
    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        error = run_once(lambda: f.add_profile(profile("x", dict(freq), [10, 0, 0]), 0, 2))
        f.add_profile(profile("y", {"a": 1}, [10, 0, 0]), 1, 2)
        d = f.create()
        d.append("a")
        return error, run_once(lambda: probs(d))

    same(scenario)


def test_negative_langsize():
    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        f.add_profile(profile("x", {"a": 9}, [10, 0, 0]), 0, 2)
        error = run_once(lambda: f.add_profile(profile("y", {"a": 1}, [10, 0, 0]), 1, -1))
        third = run_once(lambda: f.add_profile(profile("z", {"b": 1}, [10, 0, 0]), 0, -3))
        d = f.create()
        d.append("a b")
        return error, third, f.get_lang_list(), run_once(lambda: probs(d))

    same(scenario)


MIXED = ["taxi hotel", "radio", "Guten Morgen, wie geht es dir heute?", "1234"]


@pytest.mark.parametrize(
    "patch",
    [
        {"PROB_THRESHOLD": 0.6},
        {"PROB_THRESHOLD": 0.0},
        {"PROB_THRESHOLD": 0.999, "UNKNOWN_LANG": "zz"},
        {"ALPHA_DEFAULT": 3.0},
    ],
)
def test_module_functions_honour_patched_defaults(seeded, monkeypatch, patch):
    seeded(0)
    for module in (langdetect, langdetect_rs):
        for name, value in patch.items():
            monkeypatch.setattr(module.detector.Detector, name, value)
    want_langs = [run_once(lambda t=t: probs_of(langdetect.detect_langs(t))) for t in MIXED]
    want_tops = [run_once(lambda t=t: langdetect.detect(t)) for t in MIXED]
    assert [run_once(lambda t=t: probs_of(langdetect_rs.detect_langs(t))) for t in MIXED] == (
        want_langs
    )
    assert [run_once(lambda t=t: langdetect_rs.detect(t)) for t in MIXED] == want_tops
    batch = langdetect_rs.detect_langs_batch(MIXED)
    assert [None if r is None else probs_of(r) for r in batch] == [
        w if isinstance(w, list) else None for w in want_langs
    ]
    assert langdetect_rs.detect_batch(MIXED) == [
        t if isinstance(t, str) else None for t in want_tops
    ]


def test_patched_unknown_lang_leaves_the_fast_path(monkeypatch):
    langdetect_rs.detector_factory.init_factory()
    assert langdetect_rs.detector_factory._fast_state() is not False
    monkeypatch.setattr(langdetect_rs.detector.Detector, "UNKNOWN_LANG", "zz")
    assert langdetect_rs.detector_factory._fast_state() is False


def test_builtin_order_skips_hidden_entries(tmp_path, monkeypatch):
    from langdetect_rs import _core, detector_factory

    files = _core.builtin_files()
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for name in files:
        (profiles / name).write_text("{}")
    (profiles / ".DS_Store").write_text("")
    (profiles / "extra").mkdir()
    order = [".DS_Store", *reversed(files), "extra"]
    listdir = os.listdir
    monkeypatch.setattr(
        os, "listdir", lambda d: order if os.fspath(d) == str(profiles) else listdir(d)
    )

    class Finder:
        @staticmethod
        def find_spec(name):
            return type("Spec", (), {"submodule_search_locations": [str(tmp_path)]})()

    monkeypatch.setattr(detector_factory, "PathFinder", Finder)
    assert detector_factory._builtin_order() == (list(reversed(files)), len(files) + 2)


def test_load_profile_accepts_paths():
    from pathlib import Path

    builtin = langdetect_rs.DetectorFactory()
    builtin.load_profile(langdetect_rs.PROFILES_DIRECTORY)
    from_path = langdetect_rs.DetectorFactory()
    from_path.load_profile(Path(langdetect_rs.PROFILES_DIRECTORY))
    assert from_path.get_lang_list() == builtin.get_lang_list()

    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        f.load_profile(Path(langdetect.PROFILES_DIRECTORY))
        d = f.create()
        d.append("Guten Morgen, wie geht es dir heute?")
        return f.get_lang_list(), probs(d)

    same(scenario)


def test_builtin_load_keeps_langsize_with_skipped_entries(tmp_path, monkeypatch, seeded):
    import shutil

    from langdetect_rs import detector_factory

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for name in os.listdir(langdetect.PROFILES_DIRECTORY):
        source = os.path.join(langdetect.PROFILES_DIRECTORY, name)
        if not name.startswith(".") and os.path.isfile(source):
            shutil.copyfile(source, profiles / name)
    (profiles / ".DS_Store").write_text("")

    class Finder:
        @staticmethod
        def find_spec(name):
            return type("Spec", (), {"submodule_search_locations": [str(tmp_path)]})()

    monkeypatch.setattr(detector_factory, "PathFinder", Finder)
    seeded(0)

    def scenario(m, profile):
        f = m.DetectorFactory()
        f.set_seed(0)
        f.load_profile(str(profiles) if m is langdetect else m.PROFILES_DIRECTORY)
        added = run_once(lambda: f.add_profile(profile("xx", {"a": 1}, [1, 0, 0]), 55, 56))
        d = f.create()
        d.append("a hello world")
        d.prior_map = [1 / 57] * 57
        return f.get_lang_list(), added, run_once(lambda: probs(d))

    same(scenario)


def test_load_profile_accepts_relative_paths(monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(os.path.dirname(langdetect_rs.PROFILES_DIRECTORY))
    builtin = langdetect_rs.DetectorFactory()
    builtin.load_profile(langdetect_rs.PROFILES_DIRECTORY)
    for directory in ("profiles", Path("profiles"), os.path.join("utils", "..", "profiles")):
        f = langdetect_rs.DetectorFactory()
        f.load_profile(directory)
        assert f.get_lang_list() == builtin.get_lang_list()


def test_module_functions_without_unknown_lang(seeded, monkeypatch):
    seeded(0)
    for module in (langdetect, langdetect_rs):
        monkeypatch.delattr(module.detector.Detector, "UNKNOWN_LANG")
    assert langdetect_rs.detect("hello world") == langdetect.detect("hello world")
    assert probs_of(langdetect_rs.detect_langs("radio")) == probs_of(
        langdetect.detect_langs("radio")
    )


def test_module_functions_see_a_patched_create(seeded, monkeypatch):
    seeded(0)
    for module in (langdetect, langdetect_rs):
        create = module.DetectorFactory.create

        def patched(self, alpha=None, create=create):
            d = create(self, alpha)
            d.PROB_THRESHOLD = 2.0
            d.UNKNOWN_LANG = "zz"
            return d

        monkeypatch.setattr(module.DetectorFactory, "create", patched)
    assert langdetect.detect("hello world") == "zz"
    assert langdetect_rs.detect("hello world") == "zz"
    assert langdetect_rs.detect_langs("hello world") == []
    assert langdetect_rs.detect_batch(["hello world"]) == ["zz"]


def test_standalone_check_expects_unknown():
    from check_standalone import top_of

    assert top_of(None) is None
    assert top_of([]) == "unknown"
    assert top_of([["de", 0.9], ["nl", 0.1]]) == "de"


def test_load_profile_rejects_paths_through_missing_directories():
    from pathlib import Path

    def scenario(m, profile):
        package = Path(m.PROFILES_DIRECTORY).parent
        out = []
        for middle in ("missing", "__init__.py"):
            directory = package / middle / ".." / "profiles"
            f = m.DetectorFactory()
            result = run_once(lambda f=f, d=directory: f.load_profile(d))
            out.append(result[0] if result else len(f.get_lang_list()))
        return out

    result = same(scenario)
    if os.name != "nt":  # Windows resolves "..", so both paths are the profiles directory
        assert result == ("ok", ["FileNotFoundError", "NotADirectoryError"])


def test_load_profile_accepts_equivalent_spellings():
    from pathlib import Path

    def scenario(m, profile):
        out = []
        for directory in (
            m.PROFILES_DIRECTORY + os.sep + os.curdir,
            m.PROFILES_DIRECTORY + os.sep + os.curdir + os.sep,
            Path(m.PROFILES_DIRECTORY).with_name("Profiles"),
        ):
            f = m.DetectorFactory()
            result = run_once(lambda f=f, d=directory: f.load_profile(d))
            out.append(result[0] if result else len(f.get_lang_list()))
        return out

    same(scenario)


def test_detection_after_import_through_dotdot():
    package = os.path.dirname(langdetect_rs.__file__)
    code = f"""
import sys
sys.path.insert(0, {os.path.join(package, "utils", "..", "..")!r})
import langdetect_rs
assert ".." in langdetect_rs.PROFILES_DIRECTORY, langdetect_rs.PROFILES_DIRECTORY
langdetect_rs.DetectorFactory.seed = 0
print(langdetect_rs.detect("Guten Morgen, wie geht es dir heute?"))
"""
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.stdout.strip() == "de", out.stderr
