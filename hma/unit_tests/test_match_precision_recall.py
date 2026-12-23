"""Tests for hma.metrics.match_precision_recall: precision and recall of the images HMA returns at each threshold."""

import json

import pytest

from hma.metrics.match_precision_recall import compute_match_precision_recall, first_matches, match_rows, returned_pairs
from hma.results_utils import read_csv_rows

SERIES = {"A": {"a1", "a2"}, "B": {"b1", "b2"}}
CONTENT = {"1": "a1", "2": "a2", "3": "b1", "4": "b2", "5": "o1", "6": "o2"}  # o1 and o2 belong to no series


def _match(content_id, distance):
    return {"bank_content_id": content_id, "distance": distance}


class TestReturnedPairs:
    def test_leaves_out_the_query_itself_and_unknown_content_ids(self):
        results = {0.1: {"a1": [_match("1", 0.0), _match("2", 0.05), _match("99", 0.02)]}}
        assert returned_pairs(results, CONTENT) == {0.1: {("a1", "a2"): 0.05}}

    def test_keeps_a_threshold_whose_lookups_returned_only_the_queries(self):
        assert returned_pairs({0.0: {"a1": [_match("1", 0.0)]}}, CONTENT) == {0.0: {}}

    def test_maps_anonymous_queries_back_to_their_images(self):
        assert returned_pairs({0.1: {"id_a1": [_match("2", 0.05)]}}, CONTENT, {"id_a1": "./a1"}) == {0.1: {("a1", "a2"): 0.05}}


class TestMatchRows:
    def test_counts_returned_and_missed_pairs_over_every_ordered_pair(self):
        # one right match, a wrong match between series, a wrong match from an image outside every series,
        # and a pair of two such images, which is not counted
        pairs = {0.1: {("a1", "a2"): 0.05, ("a1", "b1"): 0.08, ("o1", "b2"): 0.09, ("o1", "o2"): 0.01}}
        (row,) = match_rows(SERIES, set(CONTENT.values()), pairs)
        # 4 ordered same-series pairs; 6 * 5 ordered pairs, less the 2 between o1 and o2 and the 4 positives
        assert (row["tp"], row["fp"], row["fn"]) == (1, 2, 3)
        assert row["precision"] == pytest.approx(1 / 3) and row["recall"] == pytest.approx(1 / 4)
        assert row["fpr"] == pytest.approx(2 / 24)

    def test_reports_each_threshold_in_order(self):
        pairs = {0.2: {("a1", "a2"): 0.15, ("a2", "a1"): 0.15}, 0.0: {}}
        rows = match_rows(SERIES, set(CONTENT.values()), pairs)
        assert [(r["threshold"], r["tp"], r["recall"]) for r in rows] == [(0.0, 0, 0.0), (0.2, 2, 0.5)]


def test_first_matches_lists_each_pair_once_with_its_closest_distance_and_smallest_threshold():
    pairs = {0.2: {("a1", "a2"): 0.15, ("b1", "b2"): 0.04}, 0.1: {("b1", "b2"): 0.05}}
    assert first_matches(pairs) == [
        {"image1": "b1", "image2": "b2", "distance": 0.04, "threshold": 0.1},
        {"image1": "a1", "image2": "a2", "distance": 0.15, "threshold": 0.2},
    ]


@pytest.fixture
def inputs(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({name: sorted(images) for name, images in SERIES.items()}))
    anon = tmp_path / "anon.json"
    anon.write_text(json.dumps({"a1": "id_a1", "b1": "id_b1"}))
    return tmp_path, str(labels), str(anon)


def _compute(tmp_path, labels, rows, anon=None, thresholds=(0.0, 0.1)):
    results = tmp_path / "threshold.csv"
    results.write_text("image,threshold,bank_content_id,distance\n" + "".join(f"{row}\n" for row in rows))
    out = tmp_path / "match.csv"
    compute_match_precision_recall(
        str(results), labels, CONTENT, thresholds, str(out), str(tmp_path / "match.png"), "clip_float", anon
    )
    return [(r["distance"], r["tp"], r["fp"], r["fn"]) for r in read_csv_rows(out)]


def test_compute_writes_a_row_per_threshold_from_anonymised_results(inputs):
    tmp_path, labels, anon = inputs
    rows = ["id_a1,0.0,1,0.0", "id_a1,0.1,1,0.0", "id_a1,0.1,2,0.08", "id_b1,0.1,3,0.0", "id_b1,0.1,1,0.09"]
    assert _compute(tmp_path, labels, rows, anon) == [("0.0", "0", "0", "4"), ("0.1", "1", "1", "3")]


def test_compute_keeps_a_threshold_that_returned_nothing(inputs):
    tmp_path, labels, _ = inputs
    assert _compute(tmp_path, labels, ["a1,0.1,2,0.08"]) == [("0.0", "0", "0", "4"), ("0.1", "1", "0", "3")]


@pytest.mark.parametrize("rows, message", [([], "holds no matches"), (["id_x,0.1,2,0.08"], "not images of this run")])
def test_compute_refuses_results_it_cannot_map_to_the_run(inputs, rows, message):
    tmp_path, labels, anon = inputs
    with pytest.raises(ValueError, match=message):
        _compute(tmp_path, labels, rows, anon)
