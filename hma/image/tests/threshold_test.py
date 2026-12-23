import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from hma.image.tests.test_utils import get_image_files, hash_images_batch
from hma.metrics.match_precision_recall import first_matches, returned_pairs
from hma.metrics.precision_recall import distance_grid
from hma.results_utils import get_results_dir, load_content_id_mapping, write_matched_pairs, write_results
from hma.series_labels_utils import relative_name
from hma.image.series_labels_utils import image_dir
from hma.image.evaluate import Evaluator, _log_info, _log_debug, _log_warning

def suite_thresholds(signal_type: str) -> list:
    """The thresholds of the sweep: 0 to THRESHOLD_MAX in steps of THRESHOLD_STEP.

    clip compares integer bit distances (0-100); clip_float and cliphnsw compare cosine distances (0.0-1.0).
    """
    if signal_type == "clip":
        return list(range(0, int(os.getenv("THRESHOLD_MAX", "100")) + 1, int(os.getenv("THRESHOLD_STEP", "20"))))
    return [0.0, *distance_grid(float(os.getenv("THRESHOLD_MAX", "0.5")), float(os.getenv("THRESHOLD_STEP", "0.05")))]


def main():
    # Read signal_type from env (fresh each call)
    SIGNAL_TYPE = os.getenv("SIGNAL_TYPE", "clip_float")
    OUTPUT_FILE = os.getenv("OUTPUT_FILE", f"threshold_test_{SIGNAL_TYPE}_results.csv")
    
    evaluator = Evaluator()
    image_files = get_image_files()
    
    thresholds = suite_thresholds(SIGNAL_TYPE)
    print(f"[INFO] Found {len(image_files)} images. Starting threshold match test with thresholds={list(thresholds)}...")
    _log_info(f"Found {len(image_files)} images. Starting threshold match test with thresholds={list(thresholds)}...")

    # Batch hash all images upfront
    batch_size = int(os.getenv("HASH_BATCH_SIZE", "32"))
    _log_info(f"Batch hashing {len(image_files)} images (batch_size={batch_size})...")
    batch_results = hash_images_batch(evaluator, image_files, signal_type=SIGNAL_TYPE, batch_size=batch_size)
    image_hashes = {}
    for img, resp in zip(image_files, batch_results):
        if isinstance(resp, dict) and SIGNAL_TYPE in resp:
            image_hashes[img] = resp[SIGNAL_TYPE]
        else:
            _log_warning(f"Batch hash failed for {img}: {resp}")
    _log_info(f"Batch hashing complete: {len(image_hashes)}/{len(image_files)} successful")

    def test_threshold(item):
        """Worker function to test a single image-threshold combination using cached hash."""
        threshold, img = item
        signal = image_hashes.get(img)
        if not signal:
            return {
                "image": img,
                "threshold": threshold,
                "error": f"No cached hash for {img}",
                "response": ""
            }
        match_resp = evaluator.match_with_signal_threshold(signal, threshold, SIGNAL_TYPE)

        if match_resp.get("status") == "success":
            return {
                "image": img,
                "threshold": threshold,
                "matches": match_resp.get("matches", [])
            }
        else:
            return {
                "image": img,
                "threshold": threshold,
                "error": match_resp.get("error"),
                "response": match_resp.get("response")
            }
    
    # Create list of all test combinations
    test_items = [(threshold, img) for threshold in thresholds for img in image_files]
    total_tests = len(test_items)
    _log_info(f"Testing {total_tests} image-threshold combinations with parallelization...")
    
    # Parallel processing with ThreadPoolExecutor
    max_workers = int(os.getenv("MAX_WORKERS", "8"))
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(test_threshold, item): item for item in test_items}
        
        for future in tqdm(as_completed(futures), total=total_tests, desc="Threshold test progress", file=sys.stderr, ncols=80):
            try:
                result = future.result()
                results.append(result)
                num_matches = len(result.get('matches', []))
                _log_debug(f"Threshold {result.get('threshold')} for {result.get('image')}: {num_matches} matches")
            except Exception as e:
                _log_warning(f"Threshold test failed: {e}")

    output_path = write_results(results, OUTPUT_FILE, root=image_dir())
    print(f"[INFO] Threshold match test complete. Results saved to {output_path}")
    _log_info(f"Threshold match test complete. Results saved to {output_path}")
    write_matches(results, SIGNAL_TYPE)


def write_matches(results: list, signal_type: str) -> None:
    """Write each image pair that a lookup returned, once, to threshold_matches_<signal_type>.csv."""
    try:
        content_id_to_image = load_content_id_mapping(get_results_dir(), signal_type)
    except ValueError as e:  # a suite run on its own has no upload in its results folder
        _log_warning(f"The matched pairs are not written: {e}")
        return
    root = image_dir()
    by_threshold: dict = {}
    for r in results:  # HMA returns each distance as a string
        matches = [{**m, "distance": float(m["distance"])} for m in r.get("matches", [])]
        by_threshold.setdefault(r["threshold"], {})[relative_name(r["image"], root)] = matches
    pairs = first_matches(returned_pairs(by_threshold, content_id_to_image))
    path = write_matched_pairs(pairs, f"threshold_matches_{signal_type}.csv")
    print(f"[INFO] Matched pairs saved to {path}")

if __name__ == "__main__":
    main()
