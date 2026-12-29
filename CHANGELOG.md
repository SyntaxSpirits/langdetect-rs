# Changelog

## 0.1.3 - 2026-12-29

- Type information: `py.typed` and stubs for the whole public API, so mypy and pyright check
  code that uses `langdetect_rs` (with `reportMissingTypeStubs`, a `# pyright: ignore` on the
  import is no longer needed). CI checks that the stubs match the runtime (`mypy.stubtest`) and
  that the public API is fully typed (`pyright --verifytypes`).
- Wheels are built with serde 1.0.230; 1.0.229, in the lock file of 0.1.2, was yanked.

## 0.1.2 - 2026-12-27

- The built-in profiles follow `langdetect`'s load order and langsize also when its profile
  directory contains hidden entries (such as `.DS_Store`) or subdirectories, which
  `langdetect` skips but counts.
- `DetectorFactory.load_profile` accepts the built-in profiles' path as a `pathlib.Path`, as a
  relative path or spelled in any other way the file system resolves to it, and still raises
  `langdetect`'s error for a path through a missing directory.
- `detect`, `detect_langs` and the batch functions honour a changed
  `Detector.PROB_THRESHOLD`, `ALPHA_DEFAULT`, `UNKNOWN_LANG` or `__init__`, or a changed
  `DetectorFactory.create`, as `Detector` objects already did.
- Rust: `DetectorFactory::load_builtin_with_langsize`.
- The parity script also compares the errors and results of the module functions and the batch
  functions on all 127,500 texts, compares probabilities bit for bit (`-0.0` is not `0.0`), and
  refuses to run after `install()`. The release check expects `"unknown"` from `detect_batch`
  when no language passes the threshold.

## 0.1.1 - 2026-11-15

- On free-threaded CPython, importing `langdetect_rs` now enables the GIL instead of declaring
  the module safe to run without it.
- On a Python whose `unicodedata` version has no built-in `str.isupper()` tables,
  `langdetect_rs` warns on import (`RuntimeWarning`) that it uses the Unicode 17.0 tables.
- CI tests CPython 3.15 and free-threaded 3.14, and checks a wheel installed without
  `langdetect` against the results `langdetect` gives on the same machine. Releases are
  published only after the built wheel and sdist pass that check in clean environments.
- README: processing large corpora and dataframes in chunks with the batch functions.

## 0.1.0 - 2026-10-11

First release.

- Rust port of `langdetect` 1.0.9 with bit-identical results, including the random walk, for
  CPython 3.9 to 3.15 (`Compat` selects the `sum()` and Unicode behaviour).
- The 55 language profiles of `langdetect` are built into the binary.
- Python package `langdetect-rs`: the `langdetect` API (`detect`, `detect_langs`, `Detector`,
  `DetectorFactory`, `LangProfile`, exceptions), `detect_batch` and `detect_langs_batch` on all
  cores without the GIL, and `install()` to replace `import langdetect`.
