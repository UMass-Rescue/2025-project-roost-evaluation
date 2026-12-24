import argparse
from typing import List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from hma.metrics.common import load_and_validate_data, ensure_output_dir, classify_pairwise_by_series
from hma.results_utils import write_csv_rows


def sweep_thresholds(
    labeled_distances: List[Tuple[float, bool]], thresholds: List[float]
) -> List[dict]:
    """
    Compute precision/recall/F1/FPR at each distance threshold.
    """
    results: List[dict] = []
    total_pos = sum(1 for _, is_pos in labeled_distances if is_pos)
    total_neg = len(labeled_distances) - total_pos

    for t in thresholds:
        tp = fp = 0
        for dist, is_pos in labeled_distances:
            if dist <= t:
                if is_pos:
                    tp += 1
                else:
                    fp += 1
        results.append(rates(t, tp, fp, total_pos - tp, total_neg - fp))
    return results


def rates(threshold: float, tp: int, fp: int, fn: int, tn: int) -> dict:
    """Precision, recall, F1 and false-positive rate at one threshold, from its counts."""
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
    }


def distance_grid(max_distance: float, step: float) -> List[float]:
    """The distances to sweep: step, 2 * step, ... up to max_distance, rounded to six decimals."""
    if step <= 0 or max_distance < step:
        raise ValueError("The distance step must be positive and no larger than the maximum distance.")
    return [round(i * step, 6) for i in range(1, int(max_distance / step + 1e-9) + 1)]  # the sliver allows for rounding


def write_match_results(rows: List[dict], output_csv: str, output_plot: str, signal_type: str, distance_key: str) -> None:
    """Write a match_precision_recall results file, with the threshold in the column distance_key, and its curve."""
    write_csv_rows(
        output_csv,
        [
            {
                distance_key: row["threshold"],
                **{k: f"{row[k]:.6f}" for k in ("precision", "recall", "f1", "fpr")},
                **{k: row[k] for k in ("tp", "fp", "fn")},
            }
            for row in rows
        ],
    )
    plot_pr(rows, output_plot, signal_type)


def match_line(row: dict) -> str:
    """One threshold's row as the evaluations print it."""
    return f"d={row['threshold']}: precision {row['precision']:.3f}, recall {row['recall']:.3f}, F1 {row['f1']:.3f}"


def _auto_thresholds(labeled_distances: List[Tuple[float, bool]], num: int = 200) -> List[float]:
    """
    Generate evenly spaced thresholds over the observed distance range.
    """
    if not labeled_distances:
        return []
    distances = [d for d, _ in labeled_distances]
    d_min, d_max = min(distances), max(distances)
    if d_min == d_max:
        return [d_min]
    return np.linspace(d_min, d_max, num).tolist()


def _write_csv(rows: List[dict], output_csv: str) -> None:
    import csv

    out_path = ensure_output_dir(output_csv)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["threshold", "precision", "recall", "fpr", "tp", "fp", "fn"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "threshold": row["threshold"],
                    "precision": f"{row['precision']:.6f}",
                    "recall": f"{row['recall']:.6f}",
                    "fpr": f"{row['fpr']:.6f}",
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                }
            )


def plot_pr(rows: List[dict], output_plot: str, signal_type: str) -> None:
    if not MATPLOTLIB_AVAILABLE or not rows:
        return
    
    recalls = np.array([r["recall"] for r in rows])
    precisions = np.array([r["precision"] for r in rows])
    
    # Add initial point at (0, 1.0) for recall=0
    recalls = np.concatenate([[0.0], recalls])
    precisions = np.concatenate([[1.0], precisions])
    
    # Sort by recall (should already be sorted from threshold sweep, but ensure it)
    sorted_indices = np.argsort(recalls)
    recalls = recalls[sorted_indices]
    precisions = precisions[sorted_indices]
    
    # Apply interpolation to get monotonically decreasing precision (convex hull)
    # For each recall level, use the maximum precision from that point onward
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, marker="o", linewidth=1.5, markersize=3)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Classification Precision-Recall (threshold sweep) [{signal_type}]")
    plt.xlim([0, 1])
    plt.ylim([0, 1.05])
    plt.grid(True, alpha=0.3)
    out_path = ensure_output_dir(output_plot)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def compute_precision_recall_from_labeled(
    labeled: List[Tuple[float, bool]],
    output_csv: str,
    output_plot: Optional[str] = None,
    signal_type: str = "",
) -> None:
    """
    Sweep a distance threshold over (distance, is_same_series) pairs and write
    precision/recall/FPR to CSV (and a curve to output_plot, if given).
    Distances are "smaller is more similar".
    """
    thresholds = _auto_thresholds(labeled)
    rows = sweep_thresholds(labeled, thresholds)
    _write_csv(rows, output_csv)
    if output_plot:
        plot_pr(rows, output_plot, signal_type)


def compute_precision_recall_from_pairwise(
    labels_path: str,
    pairwise_path: str,
    output_csv: str,
    output_plot: Optional[str] = None,
    anon_map_path: Optional[str] = None,
    signal_type: str = "",
) -> None:
    series_to_images, entries, id_to_path = load_and_validate_data(
        labels_path, pairwise_path, anon_map_path
    )
    labeled = classify_pairwise_by_series(series_to_images, entries, id_to_path)
    compute_precision_recall_from_labeled(labeled, output_csv, output_plot, signal_type)


def main():
    parser = argparse.ArgumentParser(
        description="Compute classification PR (threshold sweep) from pairwise distances."
    )
    parser.add_argument("--labels", required=True, help="Path to labels JSON.")
    parser.add_argument("--pairwise", required=True, help="Path to pairwise results JSON.")
    parser.add_argument("--output_csv", required=True, help="Output CSV path.")
    parser.add_argument("--output_plot", help="Optional output plot path.")
    parser.add_argument("--anon_map", help="Optional anon ID map JSON.")
    parser.add_argument("--signal_type", default="", help="Signal type label for plots.")
    args = parser.parse_args()

    compute_precision_recall_from_pairwise(
        args.labels,
        args.pairwise,
        args.output_csv,
        args.output_plot,
        args.anon_map,
        args.signal_type,
    )


if __name__ == "__main__":
    main()

