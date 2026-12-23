# Image evaluation command reference

The services must be running before any command below: complete "Start the services" in the root
[README.md](../../../README.md#start-the-services). Commands that start with `docker compose run`
run in the `evaluation` container, which sees the repository at `/build`; the other commands run
directly on the host, from the repository root. The result files are described in [hma/README.md](../../README.md#result-files),
and what each test suite measures in [EVALUATION_DESCRIPTION.md](EVALUATION_DESCRIPTION.md).

## Smoke test and full evaluation

Both delete all data in HMA's database and upload the test images. The smoke test matches each
image once; the full evaluation runs the pairwise, top-k and threshold suites and then computes the
metrics, except in a run without series
([Run on other images](../../README.md#run-on-other-images)), which computes no metric.

```bash
docker compose run --rm -e BANK_NAME=SMOKE_TEST evaluation   # smoke test
docker compose run --rm -e EVAL_MODE=test evaluation         # full evaluation, clip_float
```

The evaluation uses one signal per run, selected by `SIGNAL_TYPE` (`clip_float` by default). The
integer `clip` signal must be enabled first ([hma/README.md](../../README.md#signal-types)); then:

```bash
docker compose run --rm -e EVAL_MODE=test -e SIGNAL_TYPE=clip evaluation
```

The result file names contain the signal type, for example `pairwise_clip_float_compare.csv`.

## Individual test suites

Each suite runs against the images that the most recent image smoke test or full evaluation loaded
into HMA; a video evaluation replaces them. A suite does not reset the database or compute the
metrics, and it writes its result file into a new folder under `results/evaluation_results/`. To
change the top-k size or the threshold sweep, run the suite again instead of the full evaluation.

```bash
# Pairwise distances between every pair of images
docker compose run --rm evaluation python hma/image/tests/pairwise_test.py

# Top-k matches of each image, for each k up to MAX_K (default: the largest series size plus one, or 10 without series).
# A MAX_K below the default leaves mAP@k incomplete for the larger k.
docker compose run --rm -e MAX_K=10 evaluation python hma/image/tests/topk_test.py

# Matches of each image at each threshold from 0 to THRESHOLD_MAX in steps of THRESHOLD_STEP
# (defaults 0.5 and 0.05 for clip_float; 100 and 20 for clip)
docker compose run --rm -e THRESHOLD_MAX=1.0 -e THRESHOLD_STEP=0.1 evaluation python hma/image/tests/threshold_test.py
```

`THRESHOLD_MAX` and `THRESHOLD_STEP` set the thresholds of the threshold suite and of the Match
precision-recall computed from it. The pairwise precision-recall file of the full evaluation always
uses 200 thresholds spread over the observed distances.

## Recompute the metrics

The metrics can be recomputed on the host from the result files of an existing run, for example
with another labels file. The commands use the virtual environment that `make create-env` creates.
Result files are anonymized by default, so `--anon_map` names the file that maps the identifiers
back to paths; without it, the label check fails. `--labels` names the labels file of the run: the
bundled labels file below for the bundled images, the file given in `LABELS_PATH`, or
`results/evaluation_results/<timestamp>/series_labels.json` for a run that built its labels from
series subfolders.

```bash
# Mean average precision of HMA's top-k retrieval, as map_by_series_clip_float_results.csv reports it
PYTHONPATH=. .venv/bin/python hma/metrics/map.py \
  --labels hma/image/resources/labels/images_series_labels.json \
  --topk results/evaluation_results/<timestamp>/topk_test_clip_float_results.csv \
  --content_id_map results/evaluation_results/<timestamp>/content_id_to_image_clip_float.json \
  --anon_map results/file_to_id_map/anon_id_map.json \
  --output_csv map_by_series.csv

# Mean average precision of the pairwise distances alone, without HMA's index
PYTHONPATH=. .venv/bin/python hma/metrics/map.py \
  --labels hma/image/resources/labels/images_series_labels.json \
  --pairwise results/evaluation_results/<timestamp>/pairwise_clip_float_compare.csv \
  --anon_map results/file_to_id_map/anon_id_map.json \
  --output_csv map_by_series_pairwise.csv

# Precision and recall over a threshold sweep
PYTHONPATH=. .venv/bin/python hma/metrics/precision_recall.py \
  --labels hma/image/resources/labels/images_series_labels.json \
  --pairwise results/evaluation_results/<timestamp>/pairwise_clip_float_compare.csv \
  --anon_map results/file_to_id_map/anon_id_map.json \
  --output_csv precision_recall_results.csv \
  --output_plot precision_recall_curve.png

# Distance distribution histograms
PYTHONPATH=. .venv/bin/python hma/metrics/distance_distribution.py \
  --labels hma/image/resources/labels/images_series_labels.json \
  --pairwise results/evaluation_results/<timestamp>/pairwise_clip_float_compare.csv \
  --anon_map results/file_to_id_map/anon_id_map.json \
  --output_plot distance_distribution.png \
  --signal_type clip_float
```

Result files written by earlier versions of the evaluation name each image by its full path, so they
do not match a labels file in the current format. Metrics in the current format require a new run of
the evaluation.

## Results

```bash
ls -t results/test_run_logs/ | head -1                     # the most recent log
ls -lh results/evaluation_results/<timestamp>/             # the result files of one run
head results/evaluation_results/<timestamp>/precision_recall_clip_float_results.csv
```

## Service checks

```bash
curl http://localhost:5005/c/banks                         # HMA API, from the host: lists the banks
docker compose run --rm evaluation python -c "import requests; print(requests.get('http://hma-app:5100/c/banks', timeout=10).text)"   # HMA API, from the evaluation container
docker compose exec hma-postgresql pg_isready -U postgres  # PostgreSQL accepts connections
docker compose exec hma-postgresql psql -U postgres -d media_match -c "\dt"   # HMA's tables
docker compose logs hma-app                                # HMA output
docker compose logs -f hma-app                             # HMA output, followed
```
