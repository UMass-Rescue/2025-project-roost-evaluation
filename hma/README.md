# HMA evaluation

This folder evaluates content matching with HMA (Hasher-Matcher-Actioner) from Meta's
[ThreatExchange](https://github.com/facebook/ThreatExchange) repository, for images and for video.
HMA is built from a pinned commit by the root [docker-compose.yaml](../docker-compose.yaml). This
document covers the image evaluation and the code that both evaluations share; the video evaluation
is described in [video/README.md](video/README.md).

The services must be running before any evaluation starts: complete "Start the services" in the
root [README.md](../README.md#start-the-services). The default is CPU; [GPU_SETUP.md](GPU_SETUP.md)
describes how to enable an NVIDIA GPU.

## Code layout

- `hma/` (this folder): code shared by the HMA evaluations (the HMA client in `hma_client.py`,
  logging, result writers and `metrics/`), the HMA build (`Dockerfile.hma`, `omm_config.py`,
  `resources/patches/`) and `unit_tests/`.
- `hma/image/`: the image evaluation (`evaluate.py`, `tests/`, `resources/`). The command reference
  is [image/docs/TEST_COMMANDS.md](image/docs/TEST_COMMANDS.md), and what the image evaluation
  measures is described in [image/docs/EVALUATION_DESCRIPTION.md](image/docs/EVALUATION_DESCRIPTION.md).
- `hma/video/`: the video evaluation, which hashes representative frames of each video and stores
  them in HMA. Its setup and commands are in [video/README.md](video/README.md), with
  [what it measures](video/docs/EVALUATION_DESCRIPTION.md) and
  [how frames are chosen](video/docs/FRAME_SELECTION.md).

## Run the image evaluation

Each run deletes all data in HMA's database, creates a bank, uploads every image from the input
folder (by default `hma/image/resources/images/`) and then queries HMA with each image, using the
`clip_float` signal ([Signal types](#signal-types)).

HMA rebuilds its index in the background every 60 seconds, and its lookups load the rebuilt index
within the next 30 seconds, so uploaded images are not searchable at once. Before the first query
the run waits until a lookup returns the image uploaded last. With the 30 bundled images on an
Apple M2 Max and the default CPU build, the wait took approximately 40 to 70 seconds. The run prints
a line that begins with `✗` and exits with status 1 in each of these cases:

- the run cannot clear HMA's database, or refuses to clear it because `POSTGRES_HOST` is not one of
  the local hosts listed in [Environment variables](#environment-variables). When the run refuses,
  it deletes nothing; in both cases it uploads nothing;
- the input folder holds no images;
- an upload fails or returns no content ID. Every image is uploaded before the run stops;
- the lookup does not return the image uploaded last within `INDEX_WAIT_TIMEOUT` seconds (180 by
  default);
- the smoke test or a suite cannot hash an image, a lookup fails, or a comparison of two images fails.
  The suite first writes its results file from the lookups and comparisons that succeeded. The run
  then stops without running the remaining suites or calculating the metrics.

The `✗` line gives the number of failures and names the first one. The log file names each failure.
A request that HMA does not answer within its time limit (`HMA_TIMEOUT` or `HMA_HASH_TIMEOUT`,
[Environment variables](#environment-variables)) counts as a failed request, and the log names the
setting. HMA serves one request at a time: when the run gives up on a request while still sending
images to HMA, HMA's single Gunicorn worker can wait up to 20 minutes for the rest of the request
(`--timeout 1200` in [Dockerfile.hma](Dockerfile.hma)) and answers no other request meanwhile. After
a run that stops because a request exceeded its limit, restart HMA with
`docker compose restart hma-app` before the next run. Each limit must be longer than HMA takes to
answer one request of its kind on the hardware in use, including the time the request waits behind
other requests; a shorter limit makes requests fail that HMA would answer.

```bash
docker compose run --rm -e BANK_NAME=SMOKE_TEST evaluation   # smoke test: matches each image once
docker compose run --rm -e EVAL_MODE=test evaluation         # full evaluation: all suites, then the metrics
```

The smoke test ends with `✓ Smoke test completed.`. The full evaluation prints
`✓ All tests completed.` and then one line for each metric file it writes. The same runs on the host
are `make smoke-test` and `make run-evaluation`. Further variants (top-k size, threshold sweep,
individual suites, recomputing the metrics) are listed in
[image/docs/TEST_COMMANDS.md](image/docs/TEST_COMMANDS.md).

The 30 bundled images form four series: three series of 3 or 4 photographs of one person each, and
one series of 19 images, one photograph and 18 edited copies of it (blurred, sharpened, adjusted in
contrast or saturation, resized, cropped to a square, rotated and flipped). With the pinned HMA and
CLIP versions, the `clip_float` signal and the default `MAX_K` and threshold sweep, on an Apple M2 Max
with the default CPU build, the full evaluation of these images reports an mAP@1 of 0.854 and an
mAP@5 of 0.943, and a [Match precision and recall](#result-files) of 1.000 and 0.376 at the distance
0.10 and of 0.973 and 0.973 at 0.30. These values serve as a reference for checking a new setup.

### Run on other images

Set `IMAGE_INPUT_DIR` to a folder of images. The run takes the [series](#labels-file) of the images
from one of two places, or runs without series:

- **Series subfolders:** when `LABELS_PATH` is not set, each subfolder directly inside the image
  folder that holds at least two images, at any depth below it, is one series, named after the
  subfolder. The run writes the series it found to `series_labels.json` in its results folder.
- **A labels file:** `LABELS_PATH` names a [labels file](#labels-file), for example for a folder
  without subfolders.
- **No series:** when `LABELS_PATH` is not set and no subfolder holds at least two images, the run
  uploads and queries the images and writes the pairwise, top-k and threshold
  [result files](#result-files), which record the images that each image matches and at which
  distance. It computes no metric, because every metric scores matches against the series, and exits
  with status 0. A threshold can then be chosen by examining which images match at which distance:
  `threshold_matches_<signal_type>.csv` lists each pair of images that HMA returned, with its
  distance and the smallest threshold of the sweep that returned it, and the pairwise file records the
  exact distance of every pair of images. With `DEANONYMIZE_IMAGE_PATHS=1` the result files name the
  images instead of giving anonymous identifiers.

An image outside every series subfolder, or one that the labels file does not name, belongs to no
series but is uploaded and queried like the others. The mAP and the precision-recall file count a
match between it and an image of a series as a wrong match, and the distance distribution shows
their distance among the distances between images of different series, so a sample of unrelated
images placed next to the series measures false matches. A pair of two such images is left out of
the precision-recall file and the distance distribution, because no label relates them.

For a folder `data/my_images/` in the repository (Git excludes `data/`):

```bash
docker compose run --rm -e EVAL_MODE=test -e IMAGE_INPUT_DIR=/build/data/my_images evaluation

# The same folder with a labels file in it
docker compose run --rm -e EVAL_MODE=test \
  -e IMAGE_INPUT_DIR=/build/data/my_images \
  -e LABELS_PATH=/build/data/my_images/labels.json \
  evaluation
```

Before uploading any image, the run checks the image folder and the series. When the image folder
does not exist, the run prints `✗ The image folder ... does not exist.` and exits with status 1. When
a series in the labels file holds fewer than two images, or when the labels file names an image that
is not in the image folder, the run prints a line that begins with `✗ Cannot use the labels` and exits
with status 1.

### Labels file

A *series* is a group of images that the matching system is expected to recognize as similar, for
example several photographs of the same person, one scene under rotations and flips, or one image
under different filters. A labels file maps each series name to its images, and each series must
contain at least two images. The series are the ground truth of every metric.

```json
{
  "scene": ["scene-1.jpg", "scene-2.jpg"],
  "person": ["people/person-1.jpg", "people/person-2.jpg", "people/person-3.jpg"]
}
```

Each image is named by its path relative to the image folder (`IMAGE_INPUT_DIR`), so one labels
file serves a run in Docker and a run on the host. The bundled labels file,
[image/resources/labels/images_series_labels.json](image/resources/labels/images_series_labels.json),
names the bundled images in this way. The result files and the `content_id_to_image_*.json` files
name images in the same way.

## Unit tests

The unit tests in `hma/unit_tests/` replace HMA's HTTP interface with mocks and need no running
services. `make unit-test` runs them together with the Sentinel tests. To run only the HMA tests:

```bash
make create-env
.venv/bin/pip install -r hma/requirements-dev.txt
PYTHONPATH=. .venv/bin/python -m pytest hma/unit_tests -v
```

## Result files

A full evaluation (`EVAL_MODE=test`) writes its results to
`OUTPUT_DIR/evaluation_results/<timestamp>/` (by default `./results/evaluation_results/<timestamp>/`):

| File | Content |
| --- | --- |
| `pairwise_<signal_type>_compare.csv` | The distance between every pair of images |
| `topk_test_<signal_type>_results.csv` | The top-k matches of each image, for each k up to `MAX_K` |
| `threshold_test_<signal_type>_results.csv` | The matches of each image at each threshold of the sweep |
| `threshold_matches_<signal_type>.csv` | Each pair of images that a lookup of the threshold suite returned (the query image, the matched image, their distance and the smallest threshold that returned the pair), closest first |
| `content_id_to_image_<signal_type>.json` | The mapping from HMA content IDs to images, named by their paths relative to the image folder |
| `map_by_series_<signal_type>_results.csv` | Mean average precision (mAP) for each series at each k |
| `match_precision_recall_<signal_type>_results.csv` | Precision, recall, F1, false-positive rate and the true-positive, false-positive and false-negative counts of the images HMA returned at each threshold of the threshold suite |
| `match_precision_recall_<signal_type>_curve.png` | The precision-recall curve of the same thresholds |
| `precision_recall_<signal_type>_results.csv` | Precision, recall and the true-positive, false-positive and false-negative counts at 200 distance thresholds spread over the observed distances |
| `precision_recall_<signal_type>_curve.png` | The precision-recall curve |
| `distance_distribution_<signal_type>.png` | Histograms of the distances between images of the same series and of different series |

A run without series writes only the pairwise, top-k, threshold and matched-pair files and the
content ID mapping.

The Match precision-recall measures HMA's own lookups at each threshold, including the approximation
of HMA's index; the pairwise precision-recall compares every pair of images exactly, so it measures
the embeddings alone. [image/docs/EVALUATION_DESCRIPTION.md](image/docs/EVALUATION_DESCRIPTION.md)
defines how each metric counts the matches.

The mAP is computed from the top-k file and the Match precision-recall from the threshold file, each
with the content ID mapping. When the mapping is missing,
unreadable or empty, the mAP and Match lines print `✗ Cannot read the content ID mapping` or
`✗ The content ID mapping ... is not a non-empty JSON object` and neither file is written. When any
metric file cannot be written, the run still writes the other metric files, then prints
`✗ Not every metric file was written` and exits with status 1. A failure to create the bank in HMA
also ends the run with status 1.

The Match precision-recall file and the distance distribution are the inputs for choosing a match
threshold: the root [README.md](../README.md#run-on-other-data-and-choose-thresholds) explains how.

Every run also writes a log to `OUTPUT_DIR/test_run_logs/`, named `{test_run_type}_{date}_{time}.log`
(for example `smoke_20251107_115430.log`). The terminal shows progress only; the log holds the full
output with timestamps, including real file paths.

## HMA configuration

- **Source:** [facebook/ThreatExchange](https://github.com/facebook/ThreatExchange), at the commit
  given by the default of the build argument `THREATEXCHANGE_COMMIT` in
  [Dockerfile.hma](Dockerfile.hma).
- **Patch:** [resources/patches/hma.patch](resources/patches/hma.patch) adds the `lookup_topk` and
  `lookup_threshold` endpoints that the evaluations use.
- **CLIP extension:** [tx-extension-clip](https://github.com/UMass-Rescue/tx-extension-clip), at the
  commit given by the default of the build argument `TX_EXTENSION_CLIP_COMMIT` in
  [Dockerfile.hma](Dockerfile.hma).
- **Building other commits:** to build HMA from another commit without editing the Dockerfile, set
  `THREATEXCHANGE_COMMIT` or `TX_EXTENSION_CLIP_COMMIT` when building, then restart HMA:

  ```bash
  TX_EXTENSION_CLIP_COMMIT=<commit> docker compose build hma-app hma-migrations
  docker compose up -d hma-app
  ```

  Compose passes either variable whenever it is set in the environment or in a `.env` file, even
  when its value is empty; a later build without the variable returns to the pinned default. The
  build stops with an error when the commit does not exist, or when `hma.patch` does not apply to
  the ThreatExchange commit.
- **Port:** 5005 on the host, published on `127.0.0.1` only; 5100 in the container. The web
  interface is at <http://localhost:5005/ui/>.
- **Network:** `shared-hma-network`.
- **Configuration file:** [omm_config.py](omm_config.py), which enables the CLIP extension. It is
  copied into the HMA image at build time.

### Pinned dependencies

The evaluation image and the HMA image install their Python packages at exact versions, with the
exceptions listed at the end of this section, so two builds of the same commit, for the same platform
and `PYTORCH_CUDA` value, install the same versions of these packages. The current pins install
identical versions on linux/amd64 and linux/arm64; `make update-pins` records the versions for the
platform of the machine that runs it. Builds for different platforms or `PYTORCH_CUDA` values can
compute embeddings that differ in floating-point rounding.

- [constraints.txt](../constraints.txt) holds the versions of the evaluation image, and of the local
  environment that `make create-env` creates. CI runs Python 3.13; the installation and the unit
  tests were also run on Python 3.12. Python 3.11 and earlier are not supported, because scipy 1.18
  and contourpy 1.4 require Python 3.12 or later. Python 3.14 is not supported: numpy 2.2 on
  Python 3.14 can overwrite an array that a calculation still uses, for arrays of 256 KiB or more
  (32,768 or more 64-bit values), which makes results wrong or stops a run.
  `opencv-python-headless` 4.12 requires numpy below 2.3;
  [#54](https://github.com/UMass-Rescue/2025-project-roost-evaluation/issues/54) tracks the OpenCV
  limit. Raising that limit permits a later numpy release without this defect, after which Python
  3.14 can be supported again.
  [requirements.txt](../requirements.txt) lists the direct dependencies and the version ranges they
  must stay in. CI fails when the packages installed in the evaluation image differ from those
  listed in constraints.txt.
- [constraints-hma.txt](constraints-hma.txt) holds the versions of the HMA image, other than
  OpenMediaMatch and the CLIP extension, which are built from their pinned commits. torch and
  torchvision are pinned without a CUDA label, so the CPU build and each GPU build
  ([GPU_SETUP.md](GPU_SETUP.md)) install the same release; that torch release pins the CUDA
  libraries of a GPU build.
- The base images are pinned to exact Python and PostgreSQL releases in
  [Dockerfile](../Dockerfile), [Dockerfile.hma](Dockerfile.hma) and
  [docker-compose.yaml](../docker-compose.yaml).
- The development tools `pytest` and `ruff` are pinned in the `requirements-dev.txt` files; their own
  dependencies are not.

Updating the pins requires Docker and network access: `make update-pins` builds both images
without the Docker cache, and the HMA build downloads PyTorch. First change a version range in
`requirements.txt` or a commit in `Dockerfile.hma` where needed, then run:

```bash
make update-pins                                        # rewrites both files from images built without them
docker compose build evaluation hma-app hma-migrations  # builds the images from the new pins
```

Rerun the image, video and Sentinel evaluations and compare their results with those of the
previous pins before committing the new files. When the torch version changes, update the
`PYTORCH_CUDA` tables in [GPU_SETUP.md](GPU_SETUP.md) to the CUDA variants that the new release
provides. A failed `make update-pins` keeps the existing files, leaves its output in a `.txt.new`
file that git ignores, and can leave the `roost-unpinned` image, which
`docker image rm roost-unpinned` removes.

The following inputs are not pinned by this repository:

- The Sentinel image is built from a pinned commit of sentinel-api, which does not yet pin its own
  dependencies ([sentinel-api#8](https://github.com/UMass-Rescue/sentinel-api/issues/8)).
- The CLIP model weights are downloaded by name when HMA first computes an embedding.
- The build tools (for example `setuptools`) that compile `pdqhash`, `psycopg2` and
  `weighted-levenshtein` from source in the HMA image are not pinned. `pdqhash`, `psycopg2` and
  `weighted-levenshtein` do not compute the CLIP embeddings.
- The Debian packages that the Dockerfiles install with `apt-get` are not pinned, and the
  publishers of the base images update the operating-system layers under the same tags with
  security fixes.
- A GPU build also installs `triton`, `cuda-bindings`, `cuda-pathfinder` and `pyelftools`, which
  torch requires only within version ranges.
- pip is not pinned: the images use the version in their base image, and `make create-env` upgrades
  it to the newest release.

### Signal types

[omm_config.py](omm_config.py) selects the signal types HMA computes. As built, HMA computes only
`CLIPFloatSignal`. The available signals are:

- HMA built-in: `PdqSignal`, Meta's perceptual hash for images (Hamming distance, 0 to 256), and
  `VideoMD5Signal`, an MD5 hash for exact video matches.
- CLIP extension: `CLIPSignal`, the Hamming distance between 512-bit hashes (0 to 512), and
  `CLIPFloatSignal`, the cosine distance between embeddings (0.0 to 2.0; the default).

To enable another signal, uncomment it in the `signal_types` list in `omm_config.py` and run
`docker compose up --build -d hma-app`. `SIGNAL_TYPE` then selects it for a run.

### CLIP index

The CLIP extension supports two index types for `clip_float`:

- HNSW: approximate nearest-neighbor search; the default.
- Flat: exact comparison with every stored hash.

To use the flat index, uncomment `CLIP_DISABLE_HNSW_INDEX: 'true'` under the `hma-app` service in the
root `docker-compose.yaml` and run `docker compose up -d hma-app`. HMA logs the index type when it
loads the index:

```bash
docker compose logs hma-app 2>&1 | grep "CLIP_SIGNAL_INDEX_TYPE" | head -1
# CLIP_SIGNAL_INDEX_TYPE: CLIPFloatHNSWIndex (approximate/hnsw search wrapper, M=32, ef_construction=200, ef_search=128)

docker compose logs hma-app 2>&1 | grep "CLIP_MATCHER_INDEX_TYPE" | head -1
# CLIP_MATCHER_INDEX_TYPE: CLIPFloatVectorHNSWIndex (approximate/hnsw search, M=32, ef_construction=200, ef_search=128)
```

With the flat index, the lines name `CLIPFloatFlatIndex (exact/flat search wrapper)` and
`CLIPFloatVectorFlatIndex (exact/flat search)`.

## Environment variables

`EVAL_MODE` and `OUTPUT_DIR` are described in the root [README.md](../README.md#interfaces). The
variables below belong to the image evaluation, except the HMA address, the time limits and the
database settings (the rows from `HMA_HOST` through `HMA_ALLOW_DB_RESET`), which apply to the video
evaluation too; the video evaluation's own are listed in
[video/docs/EVALUATION_DESCRIPTION.md](video/docs/EVALUATION_DESCRIPTION.md) and
[video/docs/FRAME_SELECTION.md](video/docs/FRAME_SELECTION.md).

| Variable | Effect | Default |
| --- | --- | --- |
| `IMAGE_INPUT_DIR` | Folder of images to evaluate | `hma/image/resources/images/` |
| `LABELS_PATH` | Labels file that groups the images into series | The bundled labels file for the bundled images; for any other folder, labels built from its series subfolders, or no labels when it has no series subfolder ([Run on other images](#run-on-other-images)) |
| `BANK_NAME` | Bank to create in HMA | `TEST_BANK_DATA` |
| `SIGNAL_TYPE` | Signal used for matching: `clip_float`, or `clip` once enabled ([Signal types](#signal-types)) | `clip_float` |
| `MAX_K` | Largest k of the top-k suite | The number of images in the largest series of the labels file, plus one for the query's own match (20 for the bundled images); 10 for a run without series |
| `THRESHOLD_MAX` | Largest threshold of the threshold suite | `0.5` for `clip_float`, `100` for `clip` |
| `THRESHOLD_STEP` | Step of the threshold suite | `0.05` for `clip_float`, `20` for `clip` |
| `INDEX_WAIT_TIMEOUT` | Seconds to wait until HMA's lookups find the uploaded images before the run exits with status 1 | `180` |
| `OUTPUT_FILE` | Name of the results file of one suite run alone ([TEST_COMMANDS.md](image/docs/TEST_COMMANDS.md#individual-test-suites)). Not to be set for a full evaluation: all three suites would write to the one file, and the metrics would not find their inputs | The suite's file name in [Result files](#result-files) |
| `HMA_HOST`, `HMA_PORT` | HMA address. Docker Compose sets `hma-app` and `5100`; the `make` targets set `localhost` and `5005` | `host.docker.internal`, `5005` |
| `HMA_TIMEOUT` | Seconds to wait for HMA's answer to a request that does not hash images, such as a lookup, a comparison or a bank change | `60` |
| `HMA_HASH_TIMEOUT` | Seconds to wait for HMA's answer to a request that hashes images: an image upload, or a hashing request of up to 32 images by default (`HASH_BATCH_SIZE` in the image evaluation, `VIDEO_EMBED_BATCH_SIZE` in the video evaluation) | `300` |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | HMA's PostgreSQL database, which each run clears. Docker Compose sets `hma-postgresql` and `5432`; the `make` targets set `localhost` and `55432` | `hma-postgresql`, `5432`, `postgres`, `postgres`, `media_match` |
| `HMA_ALLOW_DB_RESET` | `1` lets a run clear a database whose `POSTGRES_HOST` is not `localhost`, `127.0.0.1`, `::1` or `hma-postgresql`. Without it, such a run stops with `✗` and exit status 1 before it deletes anything | not set |
| `DEANONYMIZE_IMAGE_PATHS` | `1` writes file paths into the CSV result files instead of anonymous identifiers: image paths relative to the image folder, and video paths as the video evaluation finds them | anonymization on |
| `ANON_ID_MAP_FILEPATH` | File that stores the mapping from file paths to anonymous identifiers, read before a run and updated after it | `OUTPUT_DIR/file_to_id_map/anon_id_map.json` |

The mapping file, the `content_id_to_*.json` and `series_labels.json` files, the CSV result files
of a run with `DEANONYMIZE_IMAGE_PATHS=1`, the image evaluation's logs and the terminal output of an image or video run that stops with `✗` contain the file paths of the evaluated images and videos and are not to be shared
([#51](https://github.com/UMass-Rescue/2025-project-roost-evaluation/issues/51)). The mapping file
names images by their paths relative to the image folder, so two images with the same relative path
in different image folders receive the same anonymous identifier.

## Troubleshooting

[image/docs/TEST_COMMANDS.md](image/docs/TEST_COMMANDS.md#service-checks) lists the commands that
check HMA, its database and its logs.
