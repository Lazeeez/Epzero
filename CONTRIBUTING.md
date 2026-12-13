# Contributing to Epzero

A useful first contribution can be a clearer example, a failing test for a reported bug or a fix to an integration. Start by [running your first search](docs/quickstart.md).

## Your first pull request

1. Pick one problem. For a change to a public API or file format, discuss compatibility in an issue first.
2. Fork [Epzero](https://github.com/Lazeeez/Epzero), clone your fork and create a branch with `git switch -c improve-quickstart`. Choose a branch name that describes your change.
3. Reproduce the problem. Make the smallest useful change and run the relevant checks below.
4. Review `git diff` and `git diff --check`. Stage the intended files by name. Keep local builds, data and credentials out of the commit.
5. Push the branch to your fork. Open a pull request against `main` with the problem, the result and the commands you ran.

See [how Epzero fits together](docs/architecture.md) for the repository map.

## Build and test

Run commands from the repository root. Documentation-only edits can be checked by following links and running the changed examples in a [fresh environment](docs/quickstart.md#create-an-environment).

| Change | First check |
| --- | --- |
| Python API or adapter | Install from your checkout and run the Python tests below. |
| C++ engine or bindings | Run the native tests, sanitizers and affected Python tests. |
| Search or build performance | Compare against a baseline at equal recall using the [benchmark guide](BENCHMARKS.md). |
| Storage or migrations | Review [file-format compatibility](docs/file-format.md) and test old snapshots and recovery. |
| Website | Build the [local preview](web/DEPLOY.md#local-preview) and test the changed routes. |

### Python

Use a clean environment with a supported CPython version, CMake, Ninja and a C++20 compiler. Build the checkout so the tests exercise your changes. A native source change requires reinstalling the package.

```sh
python -m pip install "./engine[test]"
python -m pip check
python -m pytest -q engine/python/tests/test_epzero.py
python -m pytest -q engine/python/tests
```

The first test command checks the core Python API. The second includes adapters and persistence. Report any skipped integrations.

### Native engine

Use CMake 3.20+ and Ninja. On Linux, WSL2 or macOS use GCC 13+ or Clang 17+. On Windows use a Visual Studio 2022 developer shell.

```sh
cmake -S engine -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
ctest --test-dir build/native --output-on-failure
```

### Sanitizers

Run the two Clang builds separately on Linux for engine changes.

```sh
cmake -S engine -B build/asan -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DEPZERO_SANITIZE=address,undefined
cmake --build build/asan
ctest --test-dir build/asan --output-on-failure

cmake -S engine -B build/tsan -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DEPZERO_SANITIZE=thread
cmake --build build/tsan
ctest --test-dir build/tsan --output-on-failure
```

Code that reads files (snapshots, the write-ahead log, metadata, the text index) has libFuzzer targets:
`-DEPZERO_BUILD_FUZZ=ON`, then `build/fuzz_<target>` for `snapshot`, `graph`, `wal`, `text` or
`metadata`. A crash it finds goes into `engine/fuzz/regressions/` with the fix.

## Validate a Python source release

A successful build from the checkout does not establish that the source distribution contains
everything a user needs. The wheels workflow separately verifies the source archive, installs
that archive in a fresh environment, and runs its packaged tests with all declared adapter
dependencies. The publishing job waits for this check. Validation reports are kept separate
from the wheels and source archive sent to the package registry.

For a local candidate, use Python 3.11+ for the archive verifier (the library's supported Python
versions remain those listed in `engine/pyproject.toml`):

```bash
python -m pip install build
python -m build --sdist --outdir dist engine
python scripts/verify_sdist.py dist/epzero-VERSION.tar.gz build/verified-source --tag vVERSION
python -m pip install "dist/epzero-VERSION.tar.gz[test]"
python -m pip check
python -m pytest -q build/verified-source/epzero-VERSION/python/tests
epzero-collection --help
```

Replace `VERSION` with the candidate version and use a fresh environment/output directory.
An optional integration can be skipped when its dependencies are absent; release validation
must install `[test]` and verify imports of LangChain's and Haystack's conformance suites as
well as LlamaIndex. Retain the resolved dependency list and test report with the artifact hashes.
The Linux source-release CI job additionally installs `pytrec-eval-terrier==0.5.11` so the
retrieval-metric comparison runs instead of skipping its optional reference implementation.
A local Linux check does not replace the supported OS/architecture/Python wheel matrix.
No release is published by these local commands. Creating a version tag triggers the existing
publication workflow; its tag must match the source-distribution version exactly.

## Measure performance changes

A change meant to make Epzero faster comes with a measurement, and so does any change to the search or
build path:

1. Build the baseline and your change side by side, and run them alternately on the same machine (at least
   two rounds each). `build/native/bench_recall` reports recall, queries per second and distances per query
   at each `ef`; `bench/compete.py` compares against other libraries.
2. Report recall and speed at equal recall, both before and after. A gain smaller than the spread between
   rounds isn't a gain.
3. Include negative results and full sweeps with your change. Keep exploratory results separate from the release table.

CI checks that recall and distance computations per query on a fixed synthetic dataset stay within their
recorded bounds (`engine/bench/regression.json`); update the bounds in the same pull request, with a
reason, if a change moves them on purpose.

## Style

- Match the code around you: C++20, `snake_case`, comments that say why rather than what, and the measured
  number behind any tuning constant.
- Public headers document thread safety and failure behaviour for every function.
- Errors are exceptions in C++ (`std::invalid_argument`, `std::runtime_error`, ...) and become Python
  exceptions through the bindings.
- Keep pull requests focused: one change, with its tests and its measurement.

## File formats

Saved indexes are a compatibility promise; see [docs/file-format.md](docs/file-format.md) before changing
anything that is written to disk.

## Reporting a bug

Use the issue templates. For a wrong or slow result, include `epzero.__version__`, `epzero.machine()`, the
index's `plan` (`print(index.plan)`), and a way to reproduce it.
