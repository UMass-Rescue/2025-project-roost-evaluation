# 2025 Project Roost Evaluation

Reproducible evaluations of the detection features that the UMass Rescue Lab contributes to
ROOST's Coop review console: semantic hashing of images and videos, and the Sentinel grooming
detector.

## Overview

**Who.** The UMass Rescue Lab, a computer science research group at the University of
Massachusetts Amherst that works to rescue children from internet-based victimization, maintains
this repository. [ROOST](https://roost.tools/) (Robust Open Online Safety Tools) is a global,
independent nonprofit that builds open source online safety tools as a public good, among them
Coop, a review console in which trust-and-safety teams review content flagged by people and by
automated tools. The repository is written for trust-and-safety engineers who run Coop, or plan
to, and need to know how well its detection features perform on their own content.

**What.** The lab contributes three detection features to Coop, and this repository evaluates
each of them against labeled data:

- **Image matching.** Meta's Hasher-Matcher-Actioner (HMA) compares content with banks of known
  content. The lab's CLIP extension adds semantic hashing (the `clip_float` signal), which matches
  images that show similar content, not only near-identical copies.
- **Video matching.** The same CLIP signal applied to representative frames chosen from each video.
- **Sentinel.** A detector that scores how closely a conversation resembles known examples of
  grooming.

Each evaluation loads a labeled dataset into the service and queries the service with it. The
image and video evaluations report precision, recall, mean average precision (mAP) and distance
distributions across a range of distance thresholds; the Sentinel evaluation reports precision and
recall across a range of score thresholds.

**When.** The evaluations are run before a feature is relied on, to measure its limitations on
content similar to the content it will process; when choosing the thresholds to configure for a
deployment; and after a change to a model, a setting or a dataset, to compare the results with an
earlier run.

**Where.** All components run locally in Docker Compose: the evaluation scripts, an HMA service
built from a pinned commit of Meta's [ThreatExchange](https://github.com/facebook/ThreatExchange)
repository, and a Sentinel service built from a pinned commit of
[sentinel-api](https://github.com/UMass-Rescue/sentinel-api). No evaluated content leaves the
machine.

**Why.** Machine-learning detectors make errors, and in child-safety work both kinds of error are
costly: a missed match leaves harmful content in place, and a false match sends harmless content to
a human reviewer. The lab publishes an evaluation of every feature it contributes, on publicly
available data wherever the data permit it, so that users understand the limitations of these tools
before relying on them, and so that performance can be tracked across releases.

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
- Python 3.12, 3.13 or 3.14, only for the `make` targets, which run on the host in a local virtual
  environment (`.venv/`). On Python 3.14, `make create-env` compiles numpy from source, which
  requires a C and C++ compiler and the Python development headers
  ([Pinned dependencies](hma/README.md#pinned-dependencies)).
- Optional: an NVIDIA GPU for faster hashing; [hma/GPU_SETUP.md](hma/GPU_SETUP.md) describes the
  setup. The default is CPU.

**Each image or video evaluation run deletes all data in HMA's database.** Run the evaluations
only against the HMA service that this repository starts, never against an HMA instance that holds
real banks. Docker Compose publishes HMA (port 5005), its PostgreSQL database (port 55432, user and
password `postgres`) and the Sentinel API (port 8001) on every network interface of the host, so
other machines on the networks that the host is connected to can reach them. Start the services
only on a trusted network, and stop them after the evaluations ([Cleanup](#cleanup));
[#52](https://github.com/UMass-Rescue/2025-project-roost-evaluation/issues/52) tracks binding the
HMA ports to `127.0.0.1`.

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

| Evaluation | Input settings | Result file to read | Threshold it informs |
| --- | --- | --- | --- |
| Image | `IMAGE_INPUT_DIR`: a folder of images with one subfolder per series, or a folder of images together with `LABELS_PATH`, a JSON file that groups them into series ([details](hma/README.md#run-on-other-images)). A run on a folder without series writes the matches and distances but no metrics. | `match_precision_recall_clip_float_results.csv` (HMA's lookups at each threshold from 0 to 0.5 in steps of 0.05 by default); without series, the matched pairs in `threshold_matches_clip_float.csv` | The cosine distance at or below which two images match (`clip_float`; the CLIP extension's default is 0.10) |
| Video | `VIDEO_INPUT_DIR`: a folder with one subfolder per series; a video alone in a subfolder, or directly in the folder, belongs to no series: a match between it and a video of a series counts as wrong, and a pair of two such videos is not counted. | `match_precision_recall_clip_float_results.csv` | The cosine distance at or below which a frame of one video matches a frame of another (reported from 0.05 to 0.30 in steps of 0.05 by default) |
| Sentinel | `SENTINEL_DATASET_DIR`: a dataset with a `labeled_conversations.csv` manifest ([format](sentinel/README.md#the-dataset)). | `precision_recall_results.csv` | The `rare_class_affinity_score` at or above which a conversation is flagged |

When an evaluation runs in Docker, the repository folder is mounted at `/build`: the input folders
must lie inside the repository folder, and the settings must give their paths under `/build`. Git
excludes the `data/` folder of the repository, so input folders placed there, for example
`data/my_images/` with the setting `IMAGE_INPUT_DIR=/build/data/my_images`, are not staged by
`git add` and therefore not committed by mistake.

Each precision-recall file lists, for every threshold, the counts of true positives, false
positives and false negatives together with precision and recall. A stricter threshold (a smaller
distance, or a higher score) sends no more harmless items to reviewers and misses no fewer harmful
ones; the threshold to configure depends on the cost of each kind of error in the review process.
For Sentinel, comparing runs with different `SENTINEL_SCORE_TOP_K` values also informs the `top_k`
scoring parameter ([sentinel/README.md](sentinel/README.md)).

The CSV result files replace file paths with anonymous identifiers by default
(`DEANONYMIZE_IMAGE_PATHS=1` turns this off). The following files contain the file paths (for
images, relative to the image folder) and are not to be shared: the mapping file
`results/file_to_id_map/anon_id_map.json`, the `content_id_to_*.json` and `series_labels.json`
files in each results folder, the CSV result files of a run with `DEANONYMIZE_IMAGE_PATHS=1`, the image evaluation's logs in `results/test_run_logs/`, and the terminal output of an image run that stops with `✗`. The `results/` folder is
excluded from Git.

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

- **evaluation** runs the evaluation scripts. One image, built from the root
  [Dockerfile](Dockerfile), serves all three evaluations, and the repository is mounted into it at
  `/build`. Before each image or video run it connects to **hma-postgresql** directly and deletes
  all data in HMA's database.
- **hma-app** is HMA, built by [hma/Dockerfile.hma](hma/Dockerfile.hma) from pinned commits of
  ThreatExchange and the CLIP extension, with a patch that adds the top-k and threshold lookup
  endpoints the evaluations use ([hma/resources/patches/](hma/resources/patches/)). It stores banks and hashes in **hma-postgresql**. The database schema belongs to
  HMA and is created by HMA's own migrations (the `hma-migrations` service); this repository adds
  no tables.
- **sentinel-app** is the Sentinel API, built from a pinned sentinel-api commit. It shares the
  `sentinel-data` volume with **evaluation**, because Sentinel reads bank-creation input from
  folders rather than from uploaded files.

The HMA and Sentinel evaluations are kept separate because they evaluate different kinds of data
with different metrics: retrieval and distance metrics for HMA, and classification metrics for
Sentinel. Their code and documentation are in [hma/](hma/) and [sentinel/](sentinel/).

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
