import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from hma.image.tests.test_utils import get_image_files, hash_images_batch
from hma.results_utils import write_results
from hma.image.series_labels_utils import image_dir
from hma.image.evaluate import Evaluator, _log_info, _log_debug, _log_warning, resolve_labels_path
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

    def test_topk(item):
        """Worker function to test a single image-k combination using cached hash."""
        k, img = item
        signal = image_hashes.get(img)
        if not signal:
            return {
                "image": img,
                "k": k,
                "error": f"No cached hash for {img}",
                "response": ""
            }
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
    test_items = [(k, img) for k in k_values for img in image_files]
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
                results.append(result)
                num_matches = len(result.get('matches', []))
                _log_debug(f"Top-{result.get('k')} for {result.get('image')}: {num_matches} matches")
            except Exception as e:
                _log_warning(f"Top-k test failed: {e}")

    output_path = write_results(results, OUTPUT_FILE, root=image_dir())
    print(f"[INFO] Top-k match test complete. Results saved to {output_path}")
    _log_info(f"Top-k match test complete. Results saved to {output_path}")

if __name__ == "__main__":
    main()
