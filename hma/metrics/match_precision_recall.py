"""Precision and recall of the images that HMA returns at each threshold of the image threshold suite."""

from typing import Dict, Iterable, List, Optional, Set, Tuple

from hma.metrics.common import classify_pairs_by_series, load_anon_id_map, load_labels, normalize_path
from hma.metrics.precision_recall import rates, write_match_results
from hma.metrics.retrieval_pr import closest_matches, load_retrieval_results_csv

# threshold -> query image -> the matches its lookup at that threshold returned
ResultsByThreshold = Dict[float, Dict[str, List[dict]]]
# threshold -> {(query image, matched image): distance}
PairsByThreshold = Dict[float, Dict[Tuple[str, str], float]]


def returned_pairs(
    results: ResultsByThreshold, content_id_to_image: Dict[str, str], id_to_path: Optional[Dict[str, str]] = None
) -> PairsByThreshold:
    """The image pairs that the lookups at each threshold returned, without the query's own match.

    A content ID that names no image is left out, as in closest_matches.
    """
    return {
        threshold: {
            (query, image): distance
            for query, ranked in closest_matches(by_query, content_id_to_image, id_to_path).items()
            for image, distance in ranked
        }
        for threshold, by_query in results.items()
    }


def match_rows(series_to_images: Dict[str, Set[str]], images: Set[str], pairs: PairsByThreshold) -> List[dict]:
    """Precision, recall, F1 and FPR at each threshold, over the ordered pairs of images.

    A pair of the same series that the lookups at a threshold did not return is missed there.
    """
    labeled = {image for members in series_to_images.values() for image in members}
    images = {normalize_path(image) for image in images} | labeled
    outside = len(images - labeled)
    positives = sum(len(members) * (len(members) - 1) for members in series_to_images.values())
    # classify_pairs_by_series does not count a pair of two images outside every series, so neither do the negatives
    negatives = len(images) * (len(images) - 1) - outside * (outside - 1) - positives
    rows = []
    for threshold in sorted(pairs):
        found = classify_pairs_by_series(
            series_to_images, ((q, image, d) for (q, image), d in pairs[threshold].items()), normalize=str
        )
        tp = sum(1 for _, same in found if same)
        fp = len(found) - tp
        rows.append(rates(threshold, tp, fp, positives - tp, negatives - fp))
    return rows


def first_matches(pairs: PairsByThreshold) -> List[dict]:
    """Each returned pair once, with its closest distance and the smallest threshold that returned it, closest first."""
    first: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for threshold in sorted(pairs):
        for pair, distance in pairs[threshold].items():
            closest, smallest = first.get(pair, (distance, threshold))
            first[pair] = (min(closest, distance), smallest)
    return [
        {"image1": query, "image2": image, "distance": distance, "threshold": threshold}
        for (query, image), (distance, threshold) in sorted(first.items(), key=lambda item: (item[1][0], item[0]))
    ]


def by_threshold(results_by_query: Dict[str, List[dict]]) -> ResultsByThreshold:
    """Regroup a threshold results file, as load_retrieval_results_csv reads it, by threshold."""
    grouped: ResultsByThreshold = {}
    for query, matches in results_by_query.items():
        for match in matches:
            grouped.setdefault(float(match["threshold"]), {}).setdefault(query, []).append(match)
    return grouped


def compute_match_precision_recall(
    threshold_csv: str,
    labels_path: str,
    content_id_to_image: Dict[str, str],
    thresholds: Iterable[float],
    output_csv: str,
    output_plot: str,
    signal_type: str,
    anon_map_path: Optional[str] = None,
) -> List[dict]:
    """Write the precision and recall at each of the thresholds from a threshold results file, and return its rows.

    A threshold whose lookups returned no match keeps its row, with nothing found.
    """
    results = load_retrieval_results_csv(threshold_csv, "threshold")
    if not results:
        raise ValueError(f"{threshold_csv} holds no matches.")
    id_to_path = load_anon_id_map(anon_map_path)
    images = {normalize_path(image) for image in content_id_to_image.values()}
    unknown = sorted({normalize_path(id_to_path.get(q, q) if id_to_path else q) for q in results} - images)
    if unknown:
        raise ValueError(
            f"{threshold_csv} names queries that are not images of this run, for example {unknown[0]}; "
            "the anonymous ID map may belong to another run."
        )
    pairs = returned_pairs(by_threshold(results), content_id_to_image, id_to_path)
    for threshold in thresholds:
        pairs.setdefault(float(threshold), {})
    rows = match_rows(load_labels(labels_path), images, pairs)
    write_match_results(rows, output_csv, output_plot, signal_type, "distance")
    return rows
