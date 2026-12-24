import os
import itertools
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from hma.image.tests.test_utils import get_image_files, hash_all, raise_on_failures
from hma.results_utils import write_results
from hma.image.series_labels_utils import image_dir
from hma.image.evaluate import Evaluator, _log_info, _log_debug

def main():
    # Read signal_type from env (fresh each call)
    SIGNAL_TYPE = os.getenv("SIGNAL_TYPE", "clip_float")
    OUTPUT_FILE = os.getenv("OUTPUT_FILE", f"pairwise_{SIGNAL_TYPE}_compare.csv")

    evaluator = Evaluator()
    image_files = get_image_files()
    # Print to terminal, log to file
    print(f"[INFO] Found {len(image_files)} images. Starting pairwise CLIP hash comparison...")
    _log_info(f"Found {len(image_files)} images. Starting pairwise CLIP hash comparison...")

    # Batch hash all images upfront; an image that cannot be hashed is not compared
    image_hashes, unhashed = hash_all(evaluator, image_files, SIGNAL_TYPE)

    def compare_pair(pair):
        """Worker function to compare a single pair of images."""
        img1, img2 = pair
        compare_resp = evaluator.compare_hashes(image_hashes[img1], image_hashes[img2], signal_type=SIGNAL_TYPE)
        try:
            matched, distance = compare_resp["result"]
        except (KeyError, TypeError, ValueError):
            return {"image1": img1, "image2": img2, "error": compare_resp.get("error") or f"unexpected response {compare_resp}"}
        return {"image1": img1, "image2": img2, "matched": matched, "distance": distance}

    pairs = list(itertools.combinations(image_hashes, 2))
    total_pairs = len(pairs)
    _log_info(f"Comparing {total_pairs} image pairs with parallelization...")
    
    # Parallel processing with ThreadPoolExecutor
    max_workers = int(os.getenv("MAX_WORKERS", "8"))
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(compare_pair, pair): pair for pair in pairs}
        
        for future in tqdm(as_completed(futures), total=total_pairs, desc="Pairwise test progress", file=sys.stderr, ncols=80):
            try:
                result = future.result()
            except Exception as e:
                img1, img2 = futures[future]
                result = {"image1": img1, "image2": img2, "error": f"the comparison raised {e!r}"}
            results.append(result)
            if result.get("error"):
                _log_debug(f"Comparison of {result['image1']} and {result['image2']} failed: {result['error']}")
            else:
                _log_debug(f"Compared: {result['image1']} <-> {result['image2']}, distance={result['distance']}, matched={result['matched']}")

    # write_results takes its columns from the first result, so the failed pairs are left out
    output_path = write_results([r for r in results if "error" not in r], OUTPUT_FILE, root=image_dir())
    print(f"[INFO] Pairwise CLIP comparison complete. Results saved to {output_path}")
    _log_info(f"Pairwise CLIP comparison complete. Results saved to {output_path}")
    raise_on_failures(image_files, unhashed, results, "pairwise comparisons")

if __name__ == "__main__":
    main()
