# Contributing

This document describes how to report a problem, set up the repository, run its checks and propose
a change. The [README](README.md) describes what the evaluations measure and how to run them.

## Report a problem or propose a feature

Open an issue with the **Bug report** or the **Feature request** form. For a change other than a bug
fix or a documentation correction (for example a new metric, setting or evaluation), open an issue
before writing the code, so that the design is agreed before the pull request. Issues and pull
requests are public; [Sensitive data](#sensitive-data) lists what they must not contain.

## Set up

The prerequisites are listed in [Prerequisites](README.md#prerequisites) in the README. The
following commands run the checks that need no services. Both create `.venv/` and install the lint
and test tools at the versions in `hma/requirements-dev.txt` and `sentinel/requirements-dev.txt`;
`make unit-test` also installs the packages at the versions in [constraints.txt](constraints.txt).

```bash
make lint         # runs ruff with the rules in ruff.toml
make unit-test    # runs the HMA and Sentinel unit tests
```

The smoke tests and the evaluations require the running services:
[Start the services](README.md#start-the-services) describes how to start them, and
[Run the smoke tests](README.md#run-the-smoke-tests) lists the smoke-test commands. The `evaluation`
container reads the code from the repository folder, so a change to the evaluation code in `hma/`
or `sentinel/` takes effect without a rebuild. A change to a requirements file, a constraints file,
a Dockerfile, `hma/omm_config.py` or `hma/resources/patches/` requires `docker compose build` for
the affected service.

## Checks

CI runs the checks listed in [Continuous integration](README.md#continuous-integration) on every
pull request. The smoke tests are not part of CI: the author of a change to the evaluation code, the
service configuration (`docker-compose.yaml`, `hma/omm_config.py`, `hma/resources/patches/`) or the
Dockerfiles runs the smoke test of each evaluation that the change affects, and lists the commands
under "How to try it" in the pull request.

A change to the Python code adds or updates unit tests in `hma/unit_tests/` or `sentinel/tests/`
when the behavior can be tested without the services ([HMA unit tests](hma/README.md#unit-tests),
[Sentinel unit tests](sentinel/README.md#unit-tests)); a test for a bug fix fails without the fix.

## Conventions

- Data handling uses only the Python standard library (`csv`, `pathlib`, `dataclasses`); the
  evaluation code does not use `pandas`.
- Settings are read from environment variables (for example `EVAL_MODE`, `OUTPUT_DIR` and the host
  and port of each service), not written into the code.
- HMA (from ThreatExchange), the CLIP extension and the Sentinel service are built in Docker from
  pinned commits. Their source code is never copied into this repository, apart from the patch and
  the configuration file that [NOTICE](NOTICE) lists.
- The versions in [constraints.txt](constraints.txt) and
  [hma/constraints-hma.txt](hma/constraints-hma.txt) are regenerated with `make update-pins` and
  never edited by hand; [Pinned dependencies](hma/README.md#pinned-dependencies) describes how to
  change a dependency.
- Every third-party file added to the repository (copied or adapted code, configuration or test
  data) is listed in [NOTICE](NOTICE) with its source and the terms that apply to it.
- The HMA evaluations (`hma/`) and the Sentinel evaluation (`sentinel/`) do not share modules
  ([Architecture](README.md#architecture)).

## Sensitive data

- Issues, pull requests and commit messages do not contain images, videos or conversations from a
  dataset, dataset files, or the names or paths of files from a dataset; a placeholder replaces
  each of them.
- Datasets that are not public are never committed and are obtained from their owners. Git excludes
  `data/`, `sentinel/dataset/` and the default output folder `results/`; content that is not public
  is placed in `data/` or `sentinel/dataset/`, and `OUTPUT_DIR`, when set, names a folder inside
  `results/` or outside the repository.
- Code does not write sensitive content, such as conversation text, to the terminal, to logs or to
  result files.
- The result files and logs that contain file paths are not attached to issues or pull requests;
  the README lists them at the end of
  [Run on other data and choose thresholds](README.md#run-on-other-data-and-choose-thresholds).
- Preprocessing that is specific to one dataset belongs in that dataset's own repository; this
  repository reads an export that is already cleaned and labeled.

## Pull requests

1. Create a branch from `main`, in a fork for contributors without write access to this repository.
2. Limit each pull request to one concern, and make each commit one self-contained change.
3. Update the documentation that the change affects in the same pull request.
4. Fill in the [pull request template](.github/pull_request_template.md).
5. A maintainer reviews every pull request and merges it after its CI jobs pass and the review has
   approved it.

## License

Unless the contributor explicitly states otherwise, a contribution submitted for inclusion in this
repository is licensed under the Apache License, Version 2.0, as section 5 of the [LICENSE](LICENSE)
states. No separate contributor license agreement or sign-off is required.
