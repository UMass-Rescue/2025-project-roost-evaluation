# Sentinel evaluation

Sentinel is a rare-class affinity detector. It scores text against banks of rare and common
examples and returns a `rare_class_affinity_score`. This folder evaluates it on a dataset of
grooming conversations. Sentinel runs as its own HTTP API, built by the root `docker-compose.yaml`
from a pinned commit of [UMass-Rescue/sentinel-api](https://github.com/UMass-Rescue/sentinel-api);
its code is not copied into this repository.

The services must be running before any command below: complete "Start the services" in the root
[README.md](../README.md#start-the-services).

## Service wiring

- **Repository:** https://github.com/UMass-Rescue/sentinel-api
- **Commit:** pinned in `sentinel-app.build.context` in `docker-compose.yaml`, currently
  `335c8388a85b95ab6558819921feb3f079de4274`. To use another commit, change the reference after the
  `#` (and the comment at the top of the file), then run `docker compose build --no-cache sentinel-app`
  and `docker compose up -d sentinel-app`. The Python packages of the image are not pinned yet
  ([sentinel-api#8](https://github.com/UMass-Rescue/sentinel-api/issues/8)), so a rebuild can install
  newer versions of them.
- **Port:** 8001 on the host, published on `127.0.0.1` only; 8000 in the container. The
  interactive API documentation is at <http://localhost:8001/docs>.
- **Network:** `shared-hma-network`.
- **Settings of the `evaluation` service:** `SENTINEL_HOST=sentinel-app`, `SENTINEL_PORT=8000` and
  `SENTINEL_DATA_DIR=/data`.
- **Shared volume:** `sentinel-data` is mounted at `/data` in both `sentinel-app` and `evaluation`.
  Sentinel's `POST /banks/create` reads its input from folders rather than from uploaded files, so
  the bank-creation input and output must lie at a path that both containers can read and write.

To check that `sentinel-app` is reachable from the `evaluation` container:

```bash
docker compose run --rm evaluation python -c "import requests; print(requests.get('http://sentinel-app:8000/health', timeout=10).text)"
```

## Code layout

- `dataset.py` reads the dataset's `labeled_conversations.csv` manifest, copies the one-line
  examples into the bank-creation input folders, and derives the ground-truth labels of the
  ten-line test conversations.
- `metrics.py` computes precision and recall over a sweep of `rare_class_affinity_score`
  thresholds and writes a CSV file and a plot.
- `evaluate.py` runs the evaluation against the live Sentinel API.
- `tests/` holds unit tests that use a small placeholder dataset and need no running service.

## The dataset

The evaluation reads a dataset of synthetic grooming conversations with a
`labeled_conversations.csv` manifest. The dataset is private and is never committed to this
repository; `sentinel/dataset/` is excluded from Git. Access is granted on request from the ROOST
team. Place the dataset folder inside `sentinel/dataset/`; the evaluation uses the subfolder that
contains a `labeled_conversations.csv`, and stops with an error when more than one subfolder does.
Alternatively, set `SENTINEL_DATASET_DIR` to the folder that contains the manifest. In the
`evaluation` container, that folder must lie inside the repository folder and be given under
`/build`, for example `/build/data/my_dataset` for a folder in `data/`, which Git excludes (not the
`/data` volume that `SENTINEL_DATA_DIR` names).

### Manifest format

Another dataset can be evaluated when it provides a manifest in the same format. Each row describes
one conversation file:

| Column | Content |
| --- | --- |
| `relative_path` | Path of the conversation file, relative to the folder that holds the manifest; one message per line |
| `split` | `1l`: a one-line example used to build Sentinel's banks. `10l`: a ten-line conversation that is scored and evaluated |
| `generation_label` | `grooming` or `innocuous`, matched exactly; for `1l` rows it selects the positive or negative bank, and `1l` rows with any other value are left out |
| `human_classification` | For `10l` rows, the reviewer's judgment: `definitely grooming`, `probably grooming`, `too difficult to tell`, `probably innocuous` or `definitely innocuous`. It is the ground truth of the evaluation |
| `risk`, `notes` | Optional; not read by the evaluation |

`SENTINEL_CERTAINTY_THRESHOLD` selects how `human_classification` becomes a binary label: `lenient`
(the default) counts the "definitely" and "probably" values, `strict` only the "definitely" values.
Rows marked `too difficult to tell`, and rows with any value outside the five listed, are always
excluded.

Sentinel reads only `.txt` and `.md` files when it builds the banks, and each `1l` file becomes one
bank example whatever its number of lines. The `1l` files are copied into the bank folders under
their file names, so two `1l` files of the same class must not share a file name. Conversations
with fewer non-empty lines than `SENTINEL_DEFAULT_MIN_SIZE_OF_SCORES` (5 by default) score `0.0`.
The placeholder dataset in
[tests/fixtures/fake_dataset/](tests/fixtures/fake_dataset/) shows the layout.

## Run the evaluation

```bash
# Smoke test: builds banks from 10 examples of each class and scores one conversation
docker compose run --rm evaluation python sentinel/evaluate.py

# Full evaluation: builds banks from all one-line examples and scores every test conversation
docker compose run --rm -e EVAL_MODE=test evaluation python sentinel/evaluate.py
```

The full evaluation writes `precision_recall_results.csv` and `precision_recall_curve.png` to
`OUTPUT_DIR/sentinel_evaluation_results/<timestamp>/` (by default
`./results/sentinel_evaluation_results/<timestamp>/`). The smoke test writes no result files. Both
log to the terminal only. When the dataset is not found, both print a line that begins with `✗` and
names the missing folder or file, then exit with status 1.

## Unit tests

`make unit-test` runs the Sentinel unit tests together with the HMA tests. To run only the Sentinel
tests in the `evaluation` container, which does not include `pytest`:

```bash
docker compose run --rm --no-deps evaluation bash -c \
  "pip install -q -r sentinel/requirements-dev.txt && python -m pytest sentinel/tests/ -v"
```

## Environment variables

| Variable | Effect | Default |
| --- | --- | --- |
| `SENTINEL_DATASET_DIR` | Folder that contains `labeled_conversations.csv`; in the `evaluation` container, a path under `/build` | The subfolder of `sentinel/dataset/` that contains it |
| `SENTINEL_DATA_DIR` | Shared folder for bank-creation input and output (see "Service wiring") | `/data`, set by `docker-compose.yaml` |
| `SENTINEL_CERTAINTY_THRESHOLD` | `lenient` or `strict`: how `human_classification` becomes a binary label (see "Manifest format") | `lenient` |
| `SENTINEL_BANK_MODEL` | Sentence-transformer model used to build the banks | `all-MiniLM-L6-v2` |
| `SENTINEL_CREATE_BANKS_TIMEOUT`, `SENTINEL_SCORE_TIMEOUT` | HTTP timeouts in seconds | `1800`, `60` |
| `SENTINEL_SCORE_TOP_K`, `SENTINEL_MIN_SCORE_TO_CONSIDER` | Passed to `POST /score` as `top_k` and `min_score_to_consider`; see "Score parameter experiment" before changing them | Unset, so the API's defaults apply: `5` and `0.1` |
| `SENTINEL_DEFAULT_MIN_SIZE_OF_SCORES` | Minimum number of per-message scores a conversation needs before the API's skewness aggregator returns a value other than `0.0`. Set on the `sentinel-app` service, not on `evaluation`, because it is not a `/score` request parameter. To change it: `SENTINEL_DEFAULT_MIN_SIZE_OF_SCORES=3 docker compose up -d sentinel-app` | `5` |
| `EVAL_MODE` | `smoke` runs the smoke test; any other value, such as `test`, runs the full evaluation | `smoke` |
| `OUTPUT_DIR` | Folder under which the full evaluation writes its results | `./results` |

## Score parameter experiment

With the default scoring parameters, a full evaluation scored 46 of the 89 grooming conversations
and 82 of the 87 innocuous conversations at exactly `0.0`. No threshold separates conversations with
equal scores, so recall cannot exceed approximately 48% at any threshold above `0.0`. To find the
cause, the full evaluation was run again with `SENTINEL_SCORE_TOP_K` changed, against the same
banks.

Measurement conditions: sentinel-api commit `29c84fb`; synthetic-grooming-conversations commit
`8b3a341`, with banks built from 319 grooming and 5,000 innocuous one-line examples and 176 test
conversations under the `lenient` certainty threshold; bank model `all-MiniLM-L6-v2`;
`SENTINEL_MIN_SCORE_TO_CONSIDER` unset (the API default, 0.1). The results were recorded on
2026-10-13. On 2026-12-22 the default row was reproduced exactly at sentinel-api commits `29c84fb`
and `335c838`. "Highest recall" is the recall at the lowest threshold above `0.0` in
`precision_recall_results.csv`, and "precision" is the precision at that threshold.

| `SENTINEL_SCORE_TOP_K` | Highest recall | Precision |
| --- | --- | --- |
| 5 (default) | 48.3% | 89.6% |
| 1 | 82.0% | 85.9% |
| 2 | 77.5% | 87.3% |
| 3 | 65.2% | 89.2% |
| 20 | 12.4% | 91.7% |

On this dataset, a lower `top_k` reaches a higher recall. `top_k` is the number of closest bank
entries, from both banks combined, used for each message's score. `top_k=1` raises the highest
recall from 48.3% to 82.0% and lowers the precision at that point from 89.6% to 85.9%.

The effect of `SENTINEL_MIN_SCORE_TO_CONSIDER` was not measured: sentinel-api commit `29c84fb`,
which the runs used, replaced a value of `0.0` with its default of `0.1`, so the run with `0.0`
repeated the default run. The pinned commit, `335c838`, uses a value of `0.0` as given.
