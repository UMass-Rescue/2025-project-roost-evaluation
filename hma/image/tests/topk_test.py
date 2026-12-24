import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from hma.image.tests.test_utils import get_image_files, hash_all, raise_on_failures
from hma.results_utils import write_results
from hma.image.series_labels_utils import image_dir
from hma.image.evaluate import Evaluator, _log_info, _log_debug, resolve_labels_path
from hma.metrics.common import load_labels


# The depth of a run without series, which has no largest series to size it by
NO_SERIES_MAX_K = 10


def default_max_k() -> int:
    """Enough matches for every other image of the largest series, plus the query's own match."""
    labels_file = resolve_labels_path()
    if labels_file is None:
        return NO_SERIES_MAX_K
    return max(len(images) for images in load_labels(str(labels_file)).values()) + 1

def main():
    # Read signal_type from env (fresh each call)
    SIGNAL_TYPE = os.getenv("SIGNAL_TYPE", "clip_float")
    OUTPUT_FILE = os.getenv("OUTPUT_FILE", f"topk_test_{SIGNAL_TYPE}_results.csv")
    MAX_K = int(os.getenv("MAX_K") or default_max_k())
    
    evaluator = Evaluator()
    image_files = get_image_files()
    k_values = range(1, MAX_K + 1)
    print(f"[INFO] Found {len(image_files)} images. Starting top-k match test with k values={list(k_values)}...")
    _log_info(f"Found {len(image_files)} images. Starting top-k match test with k values={list(k_values)}...")

    # Batch hash all images upfront; an image that cannot be hashed is not queried
    image_hashes, unhashed = hash_all(evaluator, image_files, SIGNAL_TYPE)

    def test_topk(item):
        """Worker function to test a single image-k combination using cached hash."""
        k, img = item
        signal = image_hashes[img]
        match_resp = evaluator.match_with_signal_topk(signal, k, SIGNAL_TYPE)

        if match_resp.get("status") == "success":
            return {
                "image": img,
                "k": k,
                "matches": match_resp.get("matches", [])
            }
        else:
            return {
                "image": img,
                "k": k,
                "error": match_resp.get("error"),
                "response": match_resp.get("response")
            }
    
    # Create list of all test combinations
    test_items = [(k, img) for k in k_values for img in image_hashes]
    total_tests = len(test_items)
    _log_info(f"Testing {total_tests} image-k combinations with parallelization...")
    
    # Parallel processing with ThreadPoolExecutor
    max_workers = int(os.getenv("MAX_WORKERS", "8"))
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(test_topk, item): item for item in test_items}
        
        for future in tqdm(as_completed(futures), total=total_tests, desc="Top-k test progress", file=sys.stderr, ncols=80):
            try:
                result = future.result()
            except Exception as e:
                k, img = futures[future]
                result = {"image": img, "k": k, "error": f"the lookup raised {e!r}"}
            results.append(result)
            if result.get("error"):
                _log_debug(f"Top-k lookup at k {result['k']} for {result['image']} failed: {result['error']}")
            else:
                num_matches = len(result.get('matches', []))
                _log_debug(f"Top-{result.get('k')} for {result.get('image')}: {num_matches} matches")

    output_path = write_results(results, OUTPUT_FILE, root=image_dir())
    print(f"[INFO] Top-k match test complete. Results saved to {output_path}")
    _log_info(f"Top-k match test complete. Results saved to {output_path}")
    raise_on_failures(image_files, unhashed, results, "top-k lookups", "k")

if __name__ == "__main__":
    main()
