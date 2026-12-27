"""Compare langdetect_rs with langdetect 1.0.9 on every text of WiLI-2018 and papluca.

For each text the full probability vector of the Detector must be identical bit for bit, and so
must the results and errors of the module functions detect(), detect_langs(), detect_batch()
and detect_langs_batch(), which take a faster path. Seeds rotate over integers, a negative, a
large integer and a string.
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict

import langdetect
from data import load

import langdetect_rs

SEEDS = [0, 1, 42, 2**40 + 7, -5, "seed"]
NO_FEATURES = langdetect.lang_detect_exception.ErrorCode.CantDetectError


def bits(probs):
    return [p.hex() for p in probs]


def ranked(result):
    return [(x.lang, x.prob.hex()) for x in result]


def call(fn, module):
    """The result of fn, or the code and message of the LangDetectException of module (an
    exception of the other package is not caught)."""
    try:
        return "ok", fn()
    except module.LangDetectException as e:
        return "error", e.code, str(e)


def outcome(module, text):
    module.detector_factory.init_factory()
    d = module.detector_factory._factory.create()
    d.append(text)
    result = call(lambda: ranked(d.get_probabilities()), module)
    return result, None if d.langprob is None else bits(d.langprob)


def top(result):
    if result[0] == "error":
        return result
    return "ok", result[1][0][0] if result[1] else "unknown"


def in_batch(result):
    """A batch gives None for a text without features and raises any other error."""
    if result[0] == "error":
        return None if result[1] == NO_FEATURES else result
    return result[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if langdetect is langdetect_rs or langdetect.DetectorFactory is langdetect_rs.DetectorFactory:
        sys.exit("langdetect is langdetect_rs (install() was called); nothing to compare with")

    texts = load("papluca") + load("wili")
    if args.limit:
        texts = random.Random(0).sample(texts, args.limit)
    mismatches = []
    by_seed = defaultdict(list)
    start = time.perf_counter()
    for i, text in enumerate(texts):
        seed = SEEDS[i % len(SEEDS)]
        langdetect.DetectorFactory.seed = langdetect_rs.DetectorFactory.seed = seed
        want = outcome(langdetect, text)
        got = outcome(langdetect_rs, text)
        functions = (
            call(lambda t=text: ranked(langdetect_rs.detect_langs(t)), langdetect_rs),
            call(lambda t=text: langdetect_rs.detect(t), langdetect_rs),
        )
        if got != want or functions != (want[0], top(want[0])):
            mismatches.append({"index": i, "seed": repr(seed), "text": text[:200]})
        by_seed[seed].append((i, want[0]))
    for seed, items in by_seed.items():
        langdetect_rs.DetectorFactory.seed = seed
        batch = [texts[i] for i, _ in items]
        langs = langdetect_rs.detect_langs_batch(batch)
        tops = langdetect_rs.detect_batch(batch)
        if len(langs) != len(items) or len(tops) != len(items):
            mismatches.append({"seed": repr(seed), "batch": "length"})
            continue
        for (i, want), got_langs, got_top in zip(items, langs, tops):
            if (None if got_langs is None else ranked(got_langs)) != in_batch(want) or (
                got_top != in_batch(top(want))
            ):
                mismatches.append({"index": i, "seed": repr(seed), "batch": True})
    report = {
        "python": sys.version.split()[0],
        "texts": len(texts),
        "mismatches": len(mismatches),
        "examples": mismatches[:20],
        "seconds": round(time.perf_counter() - start, 1),
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
