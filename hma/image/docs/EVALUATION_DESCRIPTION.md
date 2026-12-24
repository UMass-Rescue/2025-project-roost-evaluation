## Evaluation tests overview

### Top‑k Match Test (`tests/topk_test.py`)
- **Goal**: For each image, fetch the top‑K most similar matches from the local content bank.
- **How it works**: Iterates K from 1 to `MAX_K` (inclusive) and calls `Evaluator.match_local_content_topk(image_path, k, SIGNAL_TYPE)`, where `SIGNAL_TYPE` is read from the environment.
- **Inputs**:
  - Images discovered by `get_image_files()` in `tests/test_utils.py`; the directory is controlled by `IMAGE_INPUT_DIR` (env var). If unset, the bundled images in `hma/image/resources/images/` are used.
  - Env vars:
    - `SIGNAL_TYPE` (default `clip_float`; when run through `evaluate.py`, the suite receives the `SIGNAL_TYPE` of that run)
    - `MAX_K` (default: the number of images in the largest series, plus one for the query's own match; 10 for a run without series)
    - `OUTPUT_FILE` (default `topk_test_<signal_type>_results.csv`)
- **Output**: CSV with one row per match, with the columns `image`, `k`, `bank_content_id` and `distance`. A query that returns no match adds no row. When an image cannot be hashed or a query fails, the suite writes the file from the queries that succeeded, then stops the run.
- **Progress/Logging**: Shows a `tqdm` progress bar in the terminal and logs via the shared logger (`_log_info/_log_debug/_log_warning`).

### Threshold Match Test (`tests/threshold_test.py`)
- **Goal**: Test how match results change as a score threshold varies.
- **How it works**: Builds a threshold sweep based on `SIGNAL_TYPE`, then calls `Evaluator.match_local_content_threshold(image_path, threshold, SIGNAL_TYPE)`.
  - For `SIGNAL_TYPE=clip`: thresholds are integers from 0..`THRESHOLD_MAX` (inclusive) stepping by `THRESHOLD_STEP`.
  - For `SIGNAL_TYPE=clip_float`: thresholds are floats from 0.0..`THRESHOLD_MAX` (inclusive) stepping by `THRESHOLD_STEP`, rounded to six decimals.
- **Inputs**:
  - Images from `get_image_files()` in `tests/test_utils.py`; the directory is controlled by `IMAGE_INPUT_DIR` (env var). If unset, the bundled images in `hma/image/resources/images/` are used.
  - Env vars:
    - `SIGNAL_TYPE` (default `clip_float`; when run through `evaluate.py`, the suite receives the `SIGNAL_TYPE` of that run)
    - `THRESHOLD_MAX` (default `100` for `clip`, `0.5` for `clip_float`)
    - `THRESHOLD_STEP` (default `20` for `clip`, `0.05` for `clip_float`)
    - `OUTPUT_FILE` (default `threshold_test_<signal_type>_results.csv`)
- **Output**: CSV with one row per match, with the columns `image`, `threshold`, `bank_content_id` and `distance`. A query that returns no match adds no row. When an image cannot be hashed or a query fails, the suite writes the file from the queries that succeeded, then stops the run. The suite also writes `threshold_matches_<signal_type>.csv`, with each returned pair of images once, when the run's content ID mapping exists.
- **Metric**: the full evaluation computes the Match precision-recall from this file: at each threshold, the precision, recall and F1 of the images HMA returned, written to `match_precision_recall_<signal_type>_results.csv` and a curve.
- **Progress/Logging**: Uses `tqdm` for terminal progress and the shared logger for detailed logs.

### Pairwise Signal Comparison (`tests/pairwise_test.py`)
- **Goal**: Compare hashes for every unique pair of images (for the chosen `SIGNAL_TYPE`) to measure similarity.
- **How it works**:
  - First hashes all images in batches with `tests.test_utils.hash_images_batch` and keeps the `SIGNAL_TYPE` hash of each.
  - Compares all unique image pairs with `Evaluator.compare_hashes(hash1, hash2, signal_type=SIGNAL_TYPE)`.
  - Parses the compare result into a boolean `matched` and numeric `distance`.
- **Inputs**:
  - Images from `get_image_files()` in `tests/test_utils.py`; the directory is controlled by `IMAGE_INPUT_DIR` (env var). If unset, the bundled images in `hma/image/resources/images/` are used.
  - Env vars:
    - `SIGNAL_TYPE` (default `clip_float`; when run through `evaluate.py`, the suite receives the `SIGNAL_TYPE` of that run)
    - `OUTPUT_FILE` (default `pairwise_<signal_type>_compare.csv`)
- **Output**: CSV with one row per pair of images, with the columns `image1`, `image2`, `distance` and `matched`. When an image cannot be hashed or a comparison fails, the suite writes the file from the comparisons that succeeded, then stops the run.
- **Progress/Logging**: `tqdm` shows progress; detailed messages go to the shared logger.

Notes:
- All three tests discover images automatically and write results under `OUTPUT_DIR/evaluation_results/<timestamp>/` (override filename with `OUTPUT_FILE`).
- Set `IMAGE_INPUT_DIR` to point the tests at a different directory of images.
- When run through `evaluate.py`, each suite runs once, for the `SIGNAL_TYPE` of that run; `evaluate.py` sets `TEST_RUN_TIMESTAMP` so that all outputs are written to one results folder.

Anonymization and outputs: the result files, logs and mapping file, and the variables that control them, are described in [hma/README.md](../../README.md#environment-variables).
