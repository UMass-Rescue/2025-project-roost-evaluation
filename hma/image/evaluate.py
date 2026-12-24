import os
import sys
from requests import RequestException
import json
import time
from pathlib import Path
from hma.image.series_labels_utils import get_image_files, image_dir, labels_path
from hma.metrics.common import missing_images, validate_series_metadata_exists
from hma.series_labels_utils import relative_name
from hma.logging_utils import get_logger, _log_warning  # noqa: F401 (re-exported to the tests and suites)
from hma.logging_utils import setup_logging, get_log_file, _log_debug, _log_info, _log_error
from hma.hma_client import HMAClient, hma_request, match_url, wait_until_found
from hma.results_utils import get_results_dir, load_content_id_mapping, save_content_id_mapping
from datetime import datetime

# Signal type to use - defaults to clip_float
# Can be overridden via SIGNAL_TYPE env var
SIGNAL_TYPE = os.getenv("SIGNAL_TYPE", "clip_float")

class Evaluator(HMAClient):
    def match_uploaded_files(self, files_to_send, signal_type: str):
        """Match each uploaded file using batch hashing + per-file lookup.

        Raises RuntimeError after the last file when any file could not be hashed or looked up; the log names each.
        """
        batch_size = int(os.getenv("HASH_BATCH_SIZE", "32"))
        _log_info(f"Batch hashing {len(files_to_send)} files for matching (batch_size={batch_size})...")
        batch_results = self.hash_local_content_batch(files_to_send, signal_type=signal_type, batch_size=batch_size)
        failed = []
        for match_file_path, hash_resp in zip(files_to_send, batch_results):
            _log_debug(match_file_path)
            if not isinstance(hash_resp, dict) or not hash_resp.get(signal_type):
                _log_debug(f"Hash failed for {match_file_path}: {hash_resp}")
                failed.append(match_file_path)
                continue
            signal = hash_resp[signal_type]
            data = {
                'signal_type': signal_type,
                'signal': signal
            }
            try:
                response = hma_request("post", match_url, json=data)
                if response.ok:
                    match_resp = {
                        'status': 'success',
                        'matches': response.json(),
                        'signal_type': signal_type,
                        'signal': signal
                    }
                else:
                    match_resp = {'status': 'failure', 'error': response.text}
                    failed.append(match_file_path)
            except RequestException as e:
                match_resp = {'status': 'failure', 'error': str(e)}
                failed.append(match_file_path)
            _log_debug(json.dumps(match_resp, indent=2))
        if failed:
            raise RuntimeError(
                f"{len(failed)} of {len(files_to_send)} files could not be hashed or looked up, "
                f"for example {relative_name(failed[0], image_dir())}; see the log."
            )


# The test suites that a full run imports and runs
SUITES_DIR = os.path.join(os.path.dirname(__file__), "tests")

NO_SERIES_MESSAGE = (
    "No series found: no subfolder of the image folder holds at least two images and LABELS_PATH is not set. "
    "The run writes the matches and distances; mAP, precision-recall and the distance distribution need series."
)


def report_failure(message: str, log_message: str = "") -> None:
    """Print a failure line that begins with ✗ and log it (as log_message, when given) to the log file."""
    print(f"✗ {message}")
    _log_error(log_message or message, console=False)


def stop_run(message: str) -> None:
    """Report a failure, then exit with status 1."""
    report_failure(message)
    sys.exit(1)


def upload_and_wait(evaluator: Evaluator, bank_name: str) -> list:
    """Upload the images to bank_name, save their content IDs and wait until HMA's lookups find them.

    Exits with status 1 when there are no images, an upload fails or returns no content ID, or the images do not
    become searchable within INDEX_WAIT_TIMEOUT seconds.
    """
    root = image_dir()
    files_to_send = get_image_files(root)
    try:
        if not files_to_send:
            raise RuntimeError(f"No images found in {root}.")
        print(f"Uploading {len(files_to_send)} images to bank...")
        content_id_to_image = evaluator.upload_files_to_bank(files_to_send, bank_name)
        content_id_map_file = save_content_id_mapping(
            {cid: relative_name(path, root) for cid, path in content_id_to_image.items()}, SIGNAL_TYPE
        )
        _log_info(f"Saved content_id mapping to {content_id_map_file} ({len(content_id_to_image)} entries)")
        content_id, path = next(reversed(content_id_to_image.items()))
        (hashed,) = evaluator.hash_local_content_batch([path], signal_type=SIGNAL_TYPE)
        if not isinstance(hashed, dict) or not hashed.get(SIGNAL_TYPE):
            raise RuntimeError(f"Could not hash {path} to check that HMA's index is searchable: {hashed}")
        timeout = float(os.getenv("INDEX_WAIT_TIMEOUT") or 180)
        waiting = f"Waiting up to {timeout:g} seconds until HMA's lookups find the uploaded images..."
        print(waiting, flush=True)
        _log_info(waiting)
        wait_until_found(evaluator, hashed[SIGNAL_TYPE], content_id, SIGNAL_TYPE, timeout)
    except (RuntimeError, TimeoutError) as e:
        stop_run(str(e))
    _log_info("HMA's lookups find the uploaded images.")
    return files_to_send


def resolve_labels_path() -> Path | None:
    """The labels file of this run, or None without series (see labels_path in hma/image/series_labels_utils.py)."""
    return labels_path(image_dir(), get_results_dir())


def check_labels(labels_file: Path, root: Path) -> None:
    """Raise ValueError unless the labels file is valid and every labeled image is in the image folder root."""
    series = validate_series_metadata_exists(str(labels_file))
    missing = missing_images(series, {relative_name(path, root) for path in get_image_files(root)})
    if missing:
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise ValueError(
            f"{labels_file} names images that are not in {root} "
            f"(paths relative to that folder): {', '.join(missing[:5])}{more}"
        )


def calculate_metrics(results_dir, labels_file: Path) -> bool:
    """Calculate MAP (from retrieval), classification PR (from pairwise) and distance plots; return whether all were written."""
    # Import here to avoid circular dependency
    from hma.metrics.map import compute_map_from_retrieval_csv
    from hma.metrics.precision_recall import compute_precision_recall_from_pairwise
    from hma.metrics.distance_distribution import compute_distance_distribution
    from hma.metrics.match_precision_recall import compute_match_precision_recall
    from hma.metrics.precision_recall import match_line
    from hma.image.tests.threshold_test import suite_thresholds

    ok = True

    # Get anon_id_map path using same logic as PathIdStore.from_env()
    anon_map_override = os.getenv("ANON_ID_MAP_FILEPATH")
    if anon_map_override and anon_map_override.strip():
        anon_map_path = Path(anon_map_override.strip())
    else:
        output_root = Path(os.getenv("OUTPUT_DIR", "./results"))
        anon_map_path = output_root / "file_to_id_map" / "anon_id_map.json"
    
    # Without the content IDs saved at upload, no match maps back to an image; each step that needs them reports this
    try:
        content_id_to_image, mapping_error = load_content_id_mapping(results_dir, SIGNAL_TYPE), None
    except ValueError as e:
        content_id_to_image, mapping_error = {}, e

    # Look for CSV file only
    pairwise_file = results_dir / f"pairwise_{SIGNAL_TYPE}_compare.csv"
    
    if not pairwise_file.exists():
        report_failure(f"Pairwise results not found: {pairwise_file}")
        ok = False
    
    map_output_csv = results_dir / f"map_by_series_{SIGNAL_TYPE}_results.csv"
    topk_csv = results_dir / f"topk_test_{SIGNAL_TYPE}_results.csv"
    threshold_csv = results_dir / f"threshold_test_{SIGNAL_TYPE}_results.csv"
    
    # Find retrieval CSV (prefer topk, fallback to threshold)
    retrieval_csv = topk_csv if topk_csv.exists() else (threshold_csv if threshold_csv.exists() else None)
    result_type = "topk" if topk_csv.exists() else ("threshold" if threshold_csv.exists() else None)
    
    if not retrieval_csv:
        report_failure(f"No retrieval results found (topk or threshold) for {SIGNAL_TYPE}")
        ok = False
    else:
        try:
            _log_info(f"Computing MAP@k from {result_type} retrieval results for {SIGNAL_TYPE}...")
            print(f"  MAP@k ({result_type}) for {SIGNAL_TYPE}...", end=" ", flush=True)
            if mapping_error:
                raise mapping_error
            compute_map_from_retrieval_csv(
                str(retrieval_csv),
                str(labels_file),
                str(map_output_csv),
                result_type=result_type,
                anon_map_path=str(anon_map_path) if anon_map_path.exists() else None,
                content_id_to_image=content_id_to_image
            )
            print("✓")
            _log_info(f"Saved to: {map_output_csv}")
            print(f"    → {map_output_csv.name}")
        except Exception as e:
            report_failure(str(e), f"Failed to compute MAP for {SIGNAL_TYPE}: {e}")
            ok = False
    
    # Precision and recall of the images HMA returned at each threshold: the setting a deployment chooses
    match_csv = results_dir / f"match_precision_recall_{SIGNAL_TYPE}_results.csv"
    match_plot = results_dir / f"match_precision_recall_{SIGNAL_TYPE}_curve.png"
    try:
        _log_info(f"Computing Match precision-recall from threshold results for {SIGNAL_TYPE}...")
        print(f"  Match PR (threshold) for {SIGNAL_TYPE}...", end=" ", flush=True)
        if not threshold_csv.exists():
            raise ValueError(f"Threshold results not found: {threshold_csv}")
        if mapping_error:
            raise mapping_error
        rows = compute_match_precision_recall(
            str(threshold_csv),
            str(labels_file),
            content_id_to_image,
            suite_thresholds(SIGNAL_TYPE),
            str(match_csv),
            str(match_plot),
            SIGNAL_TYPE,
            str(anon_map_path) if anon_map_path.exists() else None,
        )
        print("✓")
        print(f"    → {match_csv.name}")
        print(f"    → {match_plot.name}")
        for row in rows:
            print(f"    {match_line(row)}")
    except Exception as e:
        report_failure(str(e), f"Failed to compute Match precision-recall for {SIGNAL_TYPE}: {e}")
        ok = False

    # Compute classification Precision-Recall from pairwise - measures distance quality
    pr_csv = results_dir / f"precision_recall_{SIGNAL_TYPE}_results.csv"
    pr_plot = results_dir / f"precision_recall_{SIGNAL_TYPE}_curve.png"
    try:
        _log_info(f"Computing classification Precision-Recall from pairwise for {SIGNAL_TYPE}...")
        print(f"  Classification PR (pairwise) for {SIGNAL_TYPE}...", end=" ", flush=True)
        compute_precision_recall_from_pairwise(
            str(labels_file),
            str(pairwise_file),
            str(pr_csv),
            str(pr_plot),
            str(anon_map_path) if anon_map_path.exists() else None,
            SIGNAL_TYPE,
        )
        print("✓")
        _log_info(f"Saved CSV: {pr_csv}")
        _log_info(f"Saved plot: {pr_plot}")
        print(f"    → {pr_csv.name}")
        print(f"    → {pr_plot.name}")
    except Exception as e:
        report_failure(str(e), f"Failed to compute classification PR for {SIGNAL_TYPE}: {e}")
        ok = False
    
    # Generate distance distribution histograms
    dist_output_plot = results_dir / f"distance_distribution_{SIGNAL_TYPE}.png"
    try:
        _log_info(f"Generating distance distribution plot for {SIGNAL_TYPE}...")
        print(f"  Distance distribution for {SIGNAL_TYPE}...", end=" ", flush=True)
        same, diff = compute_distance_distribution(
            str(labels_file),
            str(pairwise_file),
            str(dist_output_plot),
            SIGNAL_TYPE,
            str(anon_map_path) if anon_map_path.exists() else None
        )
        print(f"✓ ({len(same)} same-series and {len(diff)} different-series pairs)")
        _log_info(f"Saved plot: {dist_output_plot}")
        print(f"    → {dist_output_plot.name}")
    except Exception as e:
        report_failure(str(e), f"Failed to generate distance distribution for {SIGNAL_TYPE}: {e}")
        ok = False
    return ok


def run_all_tests():
    start_time = time.time()
    setup_logging("test")
    _log_info("[STARTUP] Creating fresh database for test run...")
    print("Running tests...")
    
    # Generate timestamp for this test run and pass to subprocesses
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.environ["TEST_RUN_TIMESTAMP"] = timestamp
    _log_info(f"Test run timestamp: {timestamp}")

    root = image_dir()
    if not root.is_dir():
        stop_run(f"The image folder {root} does not exist.")
    # Check the labels before anything is uploaded; the suites read them through LABELS_PATH
    try:
        labels_file = resolve_labels_path()
        if labels_file:
            check_labels(labels_file, root)
            os.environ["LABELS_PATH"] = str(labels_file)
            _log_info(f"Labels file: {labels_file}")
        else:
            print(NO_SERIES_MESSAGE)
            _log_info(NO_SERIES_MESSAGE)
    except ValueError as e:
        stop_run(f"Cannot use the labels: {e}")
    
    evaluator = Evaluator()
    evaluator.cleanup_test_environment()
    
    # Setup bank and upload images for tests that need index (topk, threshold)
    BANK_NAME = os.getenv("BANK_NAME", "TEST_BANK_DATA")
    _log_info("Setting up bank and uploading images for test run...")
    if not evaluator.setup_bank(BANK_NAME):
        stop_run(f"Could not set up bank {BANK_NAME} in HMA.")
    upload_and_wait(evaluator, BANK_NAME)
    
    test_files = [f for f in os.listdir(SUITES_DIR) if f.endswith("_test.py")]
    _log_info(f"Found {len(test_files)} test files: {test_files}")
    print(f"Found {len(test_files)} test files")
    # Flush to ensure output is visible
    sys.stdout.flush()
    
    _log_info(f"Running tests with signal_type={SIGNAL_TYPE}")
    os.environ["SIGNAL_TYPE"] = SIGNAL_TYPE
    
    for i, fname in enumerate(test_files, 1):
        print(f"[{i}/{len(test_files)}] {fname} ({SIGNAL_TYPE})")
        _log_info(f"Running {fname} ...")
        
        # Import and run test directly (no subprocess - much simpler!)
        test_name = fname.replace("_test.py", "").replace("_", " ").title()
        print(f"  {test_name}: ", end="", flush=True)
        
        try:
            # Import the test module directly
            module_name = fname.replace(".py", "")
            test_module = __import__(f"tests.{module_name}", fromlist=[module_name])
            
            # Run the test's main function directly
            if hasattr(test_module, 'main'):
                test_module.main()
                print()  # Newline after test completes
                _log_info(f"Test {fname} completed successfully")
            else:
                raise ValueError(f"Test {fname} has no main() function")
                
        except Exception as e:
            print()  # Newline on error
            import traceback
            _log_debug(traceback.format_exc())  # the log file holds the traceback; the console prints the ✗ line
            stop_run(f"{fname} failed: {e}")
    
    print(f"✓ All tests completed. Logs: {get_log_file()}")
    
    # Calculate MAP metrics; a run without series has nothing to score
    if labels_file:
        print("\nCalculating MAP metrics...")
        _log_info("Calculating MAP metrics...")
        metrics_written = calculate_metrics(get_results_dir(), labels_file)
    else:
        print(f"\nNo metrics calculated, because the run has no series. Matches and distances: {get_results_dir()}")
        metrics_written = True
    
    # Print elapsed time
    elapsed_time = time.time() - start_time
    elapsed_minutes = int(elapsed_time // 60)
    elapsed_seconds = int(elapsed_time % 60)
    print(f"\n⏱  Total time elapsed: {elapsed_minutes}m {elapsed_seconds}s")
    _log_info(f"Total time elapsed: {elapsed_minutes}m {elapsed_seconds}s ({elapsed_time:.2f}s)")
    if not metrics_written:
        stop_run("Not every metric file was written; see the lines above.")

def main():
    eval_mode = os.environ.get("EVAL_MODE", "smoke")
    test_run_type = "smoke" if eval_mode == "smoke" else "test"
    setup_logging(test_run_type)
    
    if eval_mode == "smoke":
        _log_info("[STARTUP] Creating fresh database for smoke test...")
        print("Running smoke test...")
        evaluator = Evaluator()
        evaluator.cleanup_test_environment()
        
        BANK_NAME = os.getenv("BANK_NAME", "TEST_BANK_DATA")
        if not evaluator.setup_bank(BANK_NAME):
            stop_run(f"Could not set up bank {BANK_NAME} in HMA.")
        files_to_send = upload_and_wait(evaluator, BANK_NAME)
        _log_info(f"Testing signal_type={SIGNAL_TYPE}")
        try:
            evaluator.match_uploaded_files(files_to_send, SIGNAL_TYPE)
        except RuntimeError as e:
            stop_run(str(e))
        
        print(f"✓ Smoke test completed. Logs: {get_log_file()}")
    else:
        run_all_tests()

if __name__ == '__main__':
    main()
