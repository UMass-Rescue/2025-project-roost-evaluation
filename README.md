# 2025 Project Roost Evaluation

This repository measures how well the detection features that the UMass Rescue Lab contributes to
Coop perform on labeled data. [ROOST](https://roost.tools/) (Robust Open Online Safety Tools) is a
global, independent nonprofit that builds open source online safety tools as a public good; Coop is
its review console, in which trust-and-safety teams review content flagged by people and by
automated tools. The lab, a computer science research group at the University of Massachusetts
Amherst that works to rescue children from internet-based victimization, maintains the repository.
It is written for trust-and-safety engineers who run Coop, or plan to, and need to know how these
features perform on their own content.

Three features are evaluated:

- **Image matching.** Meta's Hasher-Matcher-Actioner (HMA) compares content with banks of known
  content. The lab's CLIP extension adds semantic hashing (the `clip_float` signal), which matches
  images that show similar content, not only near-identical copies.
- **Video matching.** The same CLIP signal, applied to representative frames of each video.
- **Sentinel.** A detector that scores how closely a conversation resembles known examples of
  grooming.

Each evaluation loads a labeled dataset into its service (HMA or Sentinel), queries the service with
it, and reports precision and recall across a range of thresholds; the image and video evaluations
also report mean average precision (mAP) and distance distributions. The evaluations are run before
a feature is relied on, when choosing the thresholds of a deployment, and after a change to a model,
a setting or a dataset. Every component runs locally in Docker Compose, so no evaluated content
leaves the machine; HMA and Sentinel are built from pinned commits of
[ThreatExchange](https://github.com/facebook/ThreatExchange) and
[sentinel-api](https://github.com/UMass-Rescue/sentinel-api).

Machine-learning detectors make errors, and in child-safety work both kinds of error are costly: a
missed match leaves harmful content in place, and a false match sends harmless content to a human
reviewer. The lab publishes these evaluations, on publicly available data wherever the data permit
it, so that users know the limitations of each feature before relying on it and can track its
performance across releases.

## Datasets

| Evaluation | Dataset | How to obtain it |
| --- | --- | --- |
| Image | 30 test images in 4 series | Included in [hma/image/resources/](hma/image/resources/); [NOTICE](NOTICE) lists their sources. |
| Video | [video-series-dataset](https://github.com/UMass-Rescue/video-series-dataset): 398 clips of 3 seconds in 100 series, cut from Meta's SA-V dataset | `make fetch-video-dataset` (a download of approximately 550 MB, which takes approximately 1.1 GB on disk, because Git keeps a second copy of the files in the dataset's `.git/` folder). |
| Sentinel | Synthetic grooming conversations | Access is granted on request from the ROOST team ([roost.tools](https://roost.tools/)). Place the dataset folder inside `sentinel/dataset/`, or set `SENTINEL_DATASET_DIR` to the folder that contains its `labeled_conversations.csv`. |

A *series* is a group of items that the service is expected to match with each other, for example
several photographs of the same person, or consecutive clips of one video.

## Quick start

### Prerequisites

- Docker with Docker Compose v2
- Git
- Python 3.12 or 3.13, only for the `make` targets, which run on the host in a local virtual
  environment (`.venv/`). The targets use the interpreter that the `PYTHON` variable names or, when
  `PYTHON` is not set, the first of `python3.13`, `python3.12` and `python3` found on the PATH. They
  stop when that interpreter, or the interpreter of an existing `.venv/`, is another version; a
  `.venv/` created with another version must be removed or renamed before `make create-env` runs
  again. Python 3.14 is not supported ([Pinned dependencies](hma/README.md#pinned-dependencies)).
- Optional: an NVIDIA GPU for faster hashing; [hma/GPU_SETUP.md](hma/GPU_SETUP.md) describes the
  setup. The default is CPU.

**Each image or video evaluation run deletes all data in HMA's database.** Run the evaluations
only against the HMA service that this repository starts, never against an HMA instance that holds
real banks. A run refuses to clear the database, and stops with `✗`, when `POSTGRES_HOST` is not
`localhost`, `127.0.0.1`, `::1` or `hma-postgresql`; `HMA_ALLOW_DB_RESET=1` removes this check
([Environment variables](hma/README.md#environment-variables)). Docker Compose publishes HMA (port
5005), its PostgreSQL database (port 55432, user and password `postgres`) and the Sentinel API
(port 8001) on `127.0.0.1` only: programs on the host can connect to these ports, and other
machines cannot.

### Start the services

```bash
git clone https://github.com/UMass-Rescue/2025-project-roost-evaluation.git
cd 2025-project-roost-evaluation
docker network create shared-hma-network
docker compose build
docker compose up -d hma-app sentinel-app
```

The build downloads and builds HMA with its CLIP extension, the Sentinel service and the
`evaluation` image. `docker compose ps` lists `hma-app`, `hma-postgresql` and `sentinel-app` as
running when the services are ready.

### Run the smoke tests

```bash
docker compose run --rm evaluation python hma/video/smoke_test.py  # video, on 12 generated clips
docker compose run --rm -e BANK_NAME=SMOKE_TEST evaluation         # image
docker compose run --rm -e SENTINEL_DATASET_DIR=/build/sentinel/tests/fixtures/fake_dataset \
  evaluation python sentinel/evaluate.py                           # Sentinel, on a placeholder dataset
```

The Sentinel smoke test above runs against the placeholder dataset of the unit tests, because the
Sentinel dataset is not part of the repository ([Datasets](#datasets)). It checks that the service
creates banks and returns a score; the score has no meaning for evaluation. With the Sentinel
dataset in place, the same check runs on it with
`docker compose run --rm evaluation python sentinel/evaluate.py`
([sentinel/README.md](sentinel/README.md#run-the-evaluation)).

Each smoke test ends with a line that starts with `✓`, for example
`✓ Video smoke test passed: 12 videos, 24 frames`. The image and video evaluations write results to
`results/evaluation_results/<timestamp>/` and logs to `results/test_run_logs/`; the Sentinel
evaluation writes results to `results/sentinel_evaluation_results/<timestamp>/` and logs to the
terminal.

`make unit-test` runs the unit tests on the host; they need no services.

### Run the full evaluations

| Evaluation | Command | Documentation |
| --- | --- | --- |
| Image | `docker compose run --rm -e EVAL_MODE=test evaluation` | [hma/README.md](hma/README.md) |
| Video | `make fetch-video-dataset`, then `docker compose run --rm evaluation python hma/video/evaluate.py` | [hma/video/README.md](hma/video/README.md) |
| Sentinel | `docker compose run --rm -e EVAL_MODE=test evaluation python sentinel/evaluate.py` | [sentinel/README.md](sentinel/README.md) |

## Run on other data and choose thresholds

Results on the datasets listed above indicate how a feature behaves; they do not predict its
behavior on other content. To measure a feature on the content of a particular deployment, point an
evaluation at a labeled sample of that content:

| Evaluation | Input setting | Result file to read | Threshold it informs |
| --- | --- | --- | --- |
| Image | `IMAGE_INPUT_DIR`: a folder with one subfolder per series, or a folder of images grouped into series by the labels file named in `LABELS_PATH` ([details](hma/README.md#run-on-other-images)) | `match_precision_recall_clip_float_results.csv`; for a folder without series, `threshold_matches_clip_float.csv` | The cosine distance at or below which two images match (the CLIP extension's default is 0.10) |
| Video | `VIDEO_INPUT_DIR`: a folder with one subfolder per series ([details](hma/video/docs/EVALUATION_DESCRIPTION.md#the-suites)) | `match_precision_recall_clip_float_results.csv` | The cosine distance at or below which two frames match (the evaluation's default frame distance is 0.10) |
| Sentinel | `SENTINEL_DATASET_DIR`: a dataset with a `labeled_conversations.csv` manifest ([format](sentinel/README.md#the-dataset)) | `precision_recall_results.csv` | The `rare_class_affinity_score` at or above which a conversation is flagged |

When an evaluation runs in Docker, the repository folder is mounted at `/build`, so the input folder
must lie inside the repository folder, and the input setting must give the folder's path under
`/build`. Git excludes the `data/` folder of the repository, so a folder such as `data/my_images/`
(`IMAGE_INPUT_DIR=/build/data/my_images`) is not committed by mistake.

Each precision-recall file lists, for every threshold, the counts of true positives, false
positives and false negatives together with precision and recall. A stricter threshold (a smaller
distance, or a higher score) sends no more harmless items to reviewers and misses no fewer harmful
ones; the threshold to configure depends on the cost of each kind of error in the review process.
For Sentinel, comparing runs with different `SENTINEL_SCORE_TOP_K` values also informs the `top_k`
scoring parameter ([sentinel/README.md](sentinel/README.md)).

The CSV result files replace file paths with anonymous identifiers by default. The other files in
`results/` and the terminal output of an image or video run that stops with `✗` can contain the file
paths of the evaluated images and videos and are not to be shared
([full list](hma/README.md#environment-variables)). Git excludes the `results/` folder.

## Architecture

```mermaid
flowchart LR
    D["Datasets<br/>(image, video, Sentinel)"] --> E["evaluation<br/>(hma/ and sentinel/ scripts)"]
    E -- HTTP --> H["hma-app<br/>HMA with the CLIP extension"]
    H --> P[("hma-postgresql<br/>banks and hashes")]
    E -- "SQL: deletes all data<br/>before each HMA run" --> P
    E -- HTTP --> S["sentinel-app<br/>Sentinel API"]
    E --> R["results/<br/>metrics, plots and logs"]
```

- **evaluation** runs the scripts of all three evaluations in one image, built from the root
  [Dockerfile](Dockerfile), with the repository mounted at `/build`. Before each image or video run,
  it deletes all data in HMA's database.
- **hma-app** is HMA with the CLIP extension and a patch that adds the top-k and threshold lookups
  that the evaluations use ([hma/Dockerfile.hma](hma/Dockerfile.hma),
  [hma/resources/patches/](hma/resources/patches/)).
  HMA's own migrations (the `hma-migrations` service) create its tables in **hma-postgresql**; this
  repository adds none.
- **sentinel-app** is the Sentinel API. It reads bank-creation input from folders, so it shares the
  `sentinel-data` volume with **evaluation**.

The HMA and Sentinel evaluations use different kinds of data and different metrics (retrieval and
distance metrics for HMA, classification metrics for Sentinel), so their code and documentation are
kept separate, in [hma/](hma/) and [sentinel/](sentinel/).

## Interfaces

The `make` targets run on the host in `.venv/`; the smoke-test and evaluation targets connect to
the services on their published ports (HMA on `localhost:5005`, PostgreSQL on `localhost:55432`).

| Command | Effect |
| --- | --- |
| `make unit-test` | Runs the HMA and Sentinel unit tests. |
| `make lint` | Runs the `ruff` lint check with the rules in [ruff.toml](ruff.toml). |
| `make smoke-test` | Runs the image smoke test. |
| `make run-evaluation` | Runs the full image evaluation. |
| `make video-smoke-test` | Runs the video evaluation on 12 generated clips. |
| `make fetch-video-dataset` | Downloads the video dataset at a pinned commit. |
| `make run-video-evaluation` | Runs the full video evaluation. |
| `make update-pins` | Regenerates the pinned Python package versions of the evaluation and HMA images; requires Docker ([Pinned dependencies](hma/README.md#pinned-dependencies)). |

`EVAL_MODE` selects `smoke` (the default) or `test` for the image and Sentinel evaluations; the
video evaluation has a separate smoke-test script. `OUTPUT_DIR` selects the output folder of every
evaluation (default `./results`). The remaining settings belong to one evaluation and are listed in
its documentation.

While the services run, HMA's web interface is at <http://localhost:5005/ui/> and the Sentinel
API's interactive documentation at <http://localhost:8001/docs>.

## Continuous integration

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs `make lint`,
`make unit-test` and a build of the `evaluation` image on every pull request and every push to
`main`; the build job also checks that the image installs exactly the versions in
[constraints.txt](constraints.txt). The smoke tests require the running services and are not part
of CI.

## Troubleshooting

```bash
docker compose ps                          # status of each service
docker compose logs evaluation             # output of the evaluation container
docker compose logs | grep -i error        # errors from all services
```

[hma/image/docs/TEST_COMMANDS.md](hma/image/docs/TEST_COMMANDS.md#service-checks) and
[sentinel/README.md](sentinel/README.md) list the checks for each service.

## Cleanup

```bash
docker compose down                        # stop the services
docker compose down -v                     # also delete the HMA database and the Sentinel volume
docker compose down -v --rmi local         # also delete the images built for these services
docker network rm shared-hma-network       # remove the network
```

The HMA image alone takes approximately 2.8 GB of disk space with the default CPU build on an Apple
M2 Max. `--rmi local` keeps the PostgreSQL image, which Docker
Compose downloads rather than builds.

Delete the `results/` folder to remove the evaluation outputs, and
`hma/video/resources/video-series-dataset/` to remove the video dataset.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) describes how to report a problem, set up the repository, run
the checks and propose a change.

## License

This project is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).
Third-party files in this repository are not covered by the Apache License;
[NOTICE](NOTICE) lists each of these files with its source and the terms that apply to it.
