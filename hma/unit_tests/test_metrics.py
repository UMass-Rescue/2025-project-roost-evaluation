"""Tests for the in-memory metric entry points in hma.metrics.

The pairwise/CSV entry points and the in-memory ones must agree, since the
former now delegate to the latter.
"""

import csv
import json

import pytest

from hma.metrics.common import (
    build_image_to_series_map,
    classify_pairs_by_series,
    classify_pairwise_by_series,
)
from hma.metrics.distance_distribution import compute_distance_distribution_from_labeled
from hma.metrics.map import (
    build_rankings,
    compute_map_from_pairwise,
    compute_map_from_rankings,
    compute_map_from_retrieval_csv,
    main as map_main,
)
from hma.metrics.precision_recall import (
    compute_precision_recall_from_labeled,
    compute_precision_recall_from_pairwise,
    sweep_thresholds,
)
from hma.metrics.retrieval_pr import compute_retrieval_pr_curve, closest_matches

SERIES = {"A": {"a1", "a2", "a3"}, "B": {"b1", "b2"}}


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _pairwise_entries():
    # a-items are close to each other, b-items are close to each other, cross pairs are far
    return [
        {"image1": "a1", "image2": "a2", "distance": 0.10},
        {"image1": "a1", "image2": "a3", "distance": 0.20},
        {"image1": "a2", "image2": "a3", "distance": 0.15},
        {"image1": "b1", "image2": "b2", "distance": 0.05},
        {"image1": "a1", "image2": "b1", "distance": 0.80},
        {"image1": "a1", "image2": "b2", "distance": 0.85},
        {"image1": "a2", "image2": "b1", "distance": 0.70},
        {"image1": "a2", "image2": "b2", "distance": 0.90},
        {"image1": "a3", "image2": "b1", "distance": 0.60},
        {"image1": "a3", "image2": "b2", "distance": 0.95},
    ]


def _write_labels_and_pairwise(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({s: sorted(v) for s, v in SERIES.items()}))
    pairwise = tmp_path / "pairwise.csv"
    with open(pairwise, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image1", "image2", "distance", "matched"])
        w.writeheader()
        for e in _pairwise_entries():
            w.writerow({**e, "matched": False})
    return str(labels), str(pairwise)


class TestClassifyPairs:
    def test_labels_same_and_different_series(self):
        pairs = [("a1", "a2", 0.1), ("a1", "b1", 0.8)]
        assert classify_pairs_by_series(SERIES, pairs) == [(0.1, True), (0.8, False)]

    def test_an_item_outside_every_series_is_a_wrong_match_and_paths_are_normalised(self):
        pairs = [("./a1", "a2", 0.1), ("a1", "unlabelled", 0.4), ("unlabelled", "b1", 0.5)]
        assert classify_pairs_by_series(SERIES, pairs) == [(0.1, True), (0.4, False), (0.5, False)]

    def test_skips_a_pair_with_both_items_outside_every_series(self):
        assert classify_pairs_by_series(SERIES, [("unlabelled", "other", 0.2)]) == []

    def test_items_can_be_taken_exactly_as_they_are(self):
        series = {"s": {"./a/1.mp4", "./a/2.mp4"}}
        pairs = [("./a/1.mp4", "./a/2.mp4", 0.2)]
        assert classify_pairs_by_series(series, pairs, normalize=str) == [(0.2, True)]
        assert classify_pairs_by_series(series, pairs) == []  # the default would have rewritten the paths

    def test_pairwise_entries_version_agrees_and_applies_the_anon_map(self):
        entries = [{"image1": "1", "image2": "2", "distance": "0.25"}]
        by_entries = classify_pairwise_by_series(SERIES, entries, {"1": "a1", "2": "b2"})
        assert by_entries == classify_pairs_by_series(SERIES, [("a1", "b2", 0.25)]) == [(0.25, False)]


class TestMapFromRankings:
    def test_perfect_rankings_give_map_one(self, tmp_path):
        rankings = {
            "a1": [("a2", 0.1), ("a3", 0.2), ("b1", 0.8), ("b2", 0.9)],
            "a2": [("a1", 0.1), ("a3", 0.15), ("b1", 0.7), ("b2", 0.9)],
            "a3": [("a2", 0.15), ("a1", 0.2), ("b1", 0.6), ("b2", 0.95)],
            "b1": [("b2", 0.05), ("a3", 0.6), ("a2", 0.7), ("a1", 0.8)],
            "b2": [("b1", 0.05), ("a1", 0.85), ("a2", 0.9), ("a3", 0.95)],
        }
        out = tmp_path / "map.csv"
        compute_map_from_rankings(SERIES, rankings, str(out))
        rows = {r["series"]: r for r in _rows(out)}
        assert float(rows["A"]["map@1"]) == pytest.approx(1.0)
        assert float(rows["B"]["map@1"]) == pytest.approx(1.0)
        assert float(rows["mean"]["map@1"]) == pytest.approx(1.0)

    def test_a_wrong_first_neighbour_lowers_map_at_one(self, tmp_path):
        rankings = {
            "b1": [("a1", 0.1), ("b2", 0.2)],  # nearest is wrong
            "b2": [("b1", 0.05)],
        }
        out = tmp_path / "map.csv"
        compute_map_from_rankings({"B": {"b1", "b2"}}, rankings, str(out))
        row = _rows(out)[0]
        assert float(row["map@1"]) == pytest.approx(0.5)  # b1 misses at rank 1, b2 hits

    def test_an_item_that_is_not_returned_counts_as_missed(self, tmp_path):
        rankings = {"b1": [("b2", 0.05)], "b2": []}
        assert compute_map_from_rankings({"B": {"b1", "b2"}}, rankings, str(tmp_path / "map.csv"))["B"][0] == 0.5

    def test_the_querys_own_entry_is_ignored(self, tmp_path):
        rankings = {"b1": [("b1", 0.0), ("b2", 0.2)], "b2": [("b2", 0.0), ("b1", 0.2)]}
        out = tmp_path / "map.csv"
        compute_map_from_rankings({"B": {"b1", "b2"}}, rankings, str(out))
        assert float(_rows(out)[0]["map@1"]) == pytest.approx(1.0)

    def test_matches_the_pairwise_entry_point(self, tmp_path):
        labels, pairwise = _write_labels_and_pairwise(tmp_path)
        via_pairwise = tmp_path / "via_pairwise.csv"
        compute_map_from_pairwise(labels, pairwise, str(via_pairwise))
        via_rankings = tmp_path / "via_rankings.csv"
        compute_map_from_rankings(SERIES, build_rankings(_pairwise_entries()), str(via_rankings))
        assert via_pairwise.read_text() == via_rankings.read_text()

    def test_pairs_at_the_same_distance_are_ranked_by_name(self):
        tied = [{"image1": "a1", "image2": "b1", "distance": 0.2}, {"image1": "a1", "image2": "a2", "distance": 0.2}]
        assert build_rankings(tied)["a1"] == [("a2", 0.2), ("b1", 0.2)]


class TestPrecisionRecallFromLabeled:
    def test_sweep_reaches_full_recall_and_counts_pairs(self, tmp_path):
        labeled = classify_pairs_by_series(
            SERIES, [(e["image1"], e["image2"], e["distance"]) for e in _pairwise_entries()]
        )
        out = tmp_path / "pr.csv"
        compute_precision_recall_from_labeled(labeled, str(out))
        rows = _rows(out)
        first, last = rows[0], rows[-1]
        assert (int(first["tp"]), int(first["fp"])) == (1, 0)  # only the closest pair is under the lowest threshold
        assert float(first["precision"]) == 1.0
        # 4 same-series pairs (3 in A, 1 in B), 6 cross pairs
        assert int(last["tp"]) == 4 and int(last["fp"]) == 6
        assert float(last["recall"]) == 1.0 and float(last["fpr"]) == 1.0

    def test_matches_the_pairwise_entry_point(self, tmp_path):
        labels, pairwise = _write_labels_and_pairwise(tmp_path)
        via_pairwise = tmp_path / "via_pairwise.csv"
        compute_precision_recall_from_pairwise(labels, pairwise, str(via_pairwise))
        labeled = classify_pairwise_by_series(SERIES, _pairwise_entries())
        via_labeled = tmp_path / "via_labeled.csv"
        compute_precision_recall_from_labeled(labeled, str(via_labeled))
        assert via_pairwise.read_text() == via_labeled.read_text()

    def test_f1_counts_both_wrong_and_missed_pairs(self):
        (row,) = sweep_thresholds([(0.1, True), (0.1, False), (0.1, False), (0.5, True)], [0.2])  # tp 1, fp 2, fn 1
        assert row["f1"] == pytest.approx(2 / 5)

    def test_f1_is_zero_when_nothing_is_found(self):
        (row,) = sweep_thresholds([(0.5, True)], [0.2])
        assert row["f1"] == 0.0

    def test_no_pairs_writes_only_a_header(self, tmp_path):
        out = tmp_path / "pr.csv"
        compute_precision_recall_from_labeled([], str(out))
        assert _rows(out) == []


def test_distance_distribution_splits_same_and_different(tmp_path):
    labeled = [(0.1, True), (0.2, True), (0.9, False)]
    same, diff = compute_distance_distribution_from_labeled(labeled, str(tmp_path / "dist.png"))
    assert same == [0.1, 0.2] and diff == [0.9]


# Each query's answers from HMA, closest first. Every query matches itself, and a1's nearest
# other image is from the wrong series.
ANSWERS = {
    "a1": [("a1", 0.0), ("b1", 0.3), ("a2", 0.4), ("a3", 0.5), ("b2", 0.9)],
    "a2": [("a2", 0.0), ("a1", 0.1), ("a3", 0.2), ("b1", 0.7), ("b2", 0.9)],
    "a3": [("a3", 0.0), ("a2", 0.15), ("a1", 0.2), ("b1", 0.6), ("b2", 0.95)],
    "b1": [("b1", 0.0), ("b2", 0.05), ("a3", 0.6), ("a2", 0.7), ("a1", 0.8)],
    "b2": [("b2", 0.0), ("b1", 0.05), ("a1", 0.85), ("a2", 0.9), ("a3", 0.95)],
}
CONTENT_IDS = {str(i): item for i, item in enumerate(sorted(ANSWERS), 1)}
ITEM_TO_ID = {item: cid for cid, item in CONTENT_IDS.items()}


def _write_topk_csv(path, ks):
    """A top-k CSV as the suite writes it: the first k answers of every query, for each k in ks."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "k", "bank_content_id", "distance"])
        for k in ks:
            for query, answers in ANSWERS.items():
                for item, distance in answers[:k]:
                    w.writerow([query, k, ITEM_TO_ID[item], distance])
    return str(path)


class TestClosestMatches:
    def test_each_image_once_at_its_closest_distance_without_the_query(self):
        stacked = {"a1": [{"bank_content_id": c, "distance": d} for c, d in
                          [("1", 0.0), ("1", 0.0), ("4", 0.3), ("2", 0.4), ("4", 0.35)]]}
        assert closest_matches(stacked, CONTENT_IDS) == {"a1": [("b1", 0.3), ("a2", 0.4)]}

    def test_images_at_the_same_distance_are_ordered_by_name(self):
        tied = {"a1": [{"bank_content_id": "4", "distance": 0.2}, {"bank_content_id": "2", "distance": 0.2}]}
        assert closest_matches(tied, CONTENT_IDS) == {"a1": [("a2", 0.2), ("b1", 0.2)]}

    def test_skips_unknown_content_ids_and_applies_the_anon_map(self):
        results = {"7": [{"bank_content_id": "99", "distance": 0.1}, {"bank_content_id": "2", "distance": 0.2}]}
        assert closest_matches(results, CONTENT_IDS, id_to_path={"7": "a1"}) == {"a1": [("a2", 0.2)]}


class TestRetrievalMetrics:
    def test_map_from_topk_counts_each_neighbour_once(self, tmp_path):
        labels, _ = _write_labels_and_pairwise(tmp_path)
        stacked, once = tmp_path / "map_stacked.csv", tmp_path / "map_once.csv"
        compute_map_from_retrieval_csv(_write_topk_csv(tmp_path / "stacked.csv", range(1, 6)), labels,
                                       str(stacked), content_id_to_image=CONTENT_IDS)
        compute_map_from_retrieval_csv(_write_topk_csv(tmp_path / "once.csv", [5]), labels,
                                       str(once), content_id_to_image=CONTENT_IDS)
        assert stacked.read_text() == once.read_text()
        rows = {r["series"]: r for r in _rows(stacked)}
        assert float(rows["A"]["map@2"]) == pytest.approx((0.25 + 1 + 1) / 3)  # a1 finds a2 second

    def test_retrieval_precision_ignores_the_querys_own_match(self):
        series = {"A": {"a1", "a2"}, "B": {"b1"}}
        answers = [{"bank_content_id": ITEM_TO_ID[i], "distance": d} for i, d in [("a1", 0.0), ("a2", 0.1), ("b1", 0.6)]]
        stacked = answers[:1] + answers[:2] + answers  # as the suite writes k = 1, 2, 3
        for results in ({"a1": answers}, {"a1": sorted(stacked, key=lambda m: m["distance"])}):
            rows = compute_retrieval_pr_curve(results, series, build_image_to_series_map(series), CONTENT_IDS, max_k=2)
            assert [(r["k"], r["precision"], r["recall"]) for r in rows] == [(1, 1.0, 1.0), (2, 0.5, 1.0)]

    def test_map_command_line_refuses_an_empty_content_id_mapping(self, tmp_path):
        labels, _ = _write_labels_and_pairwise(tmp_path)
        content_ids = tmp_path / "content_id_to_image.json"
        content_ids.write_text("{}")
        with pytest.raises(ValueError, match="not a non-empty JSON object"):
            map_main(["--labels", labels, "--topk", "t.csv", "--content_id_map", str(content_ids), "--output_csv", "o.csv"])

    def test_map_command_line_recomputes_the_topk_map(self, tmp_path):
        labels, _ = _write_labels_and_pairwise(tmp_path)
        topk = _write_topk_csv(tmp_path / "topk.csv", range(1, 6))
        content_ids = tmp_path / "content_id_to_image.json"
        content_ids.write_text(json.dumps(CONTENT_IDS))
        via_function, via_cli = tmp_path / "function.csv", tmp_path / "cli.csv"
        compute_map_from_retrieval_csv(topk, labels, str(via_function), content_id_to_image=CONTENT_IDS)
        map_main(["--labels", labels, "--topk", topk, "--content_id_map", str(content_ids), "--output_csv", str(via_cli)])
        assert via_cli.read_text() == via_function.read_text()
