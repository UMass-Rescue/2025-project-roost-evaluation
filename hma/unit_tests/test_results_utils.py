"""Tests for hma.results_utils (result CSV writing, content-id mapping, anonymisation)."""

import csv
import json

import pytest

from hma import results_utils


@pytest.fixture(autouse=True)
def results_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("TEST_RUN_TIMESTAMP", "20260101_000000")
    monkeypatch.setenv("ANON_ID_MAP_FILEPATH", str(tmp_path / "anon.json"))
    return tmp_path


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_content_id_mapping_round_trips(results_env):
    mapping = {"1": "a.jpg", "2": "b.jpg"}
    path = results_utils.save_content_id_mapping(mapping, "clip_float")
    assert path.parent == results_env / "evaluation_results" / "20260101_000000"
    assert results_utils.load_content_id_mapping(path.parent, "clip_float") == mapping


@pytest.mark.parametrize(
    "content, message",
    [(None, "Cannot read"), ("{not json", "Cannot read"), ('["a.jpg"]', "not a non-empty"), ("{}", "not a non-empty")],
)
def test_load_content_id_mapping_names_a_bad_file(results_env, content, message):
    if content is not None:
        (results_env / "content_id_to_image_clip_float.json").write_text(content)
    with pytest.raises(ValueError, match=message) as error:
        results_utils.load_content_id_mapping(results_env, "clip_float")
    assert "content_id_to_image_clip_float.json" in str(error.value)


def test_write_results_topk_rows_are_anonymised_by_default():
    results = [{"image": "/data/a.jpg", "k": 2, "matches": [
        {"bank_content_id": 1, "distance": "0.1"}, {"bank_content_id": 2, "distance": "0.2"}]}]
    out = results_utils.write_results(results, "topk_test_clip_float_results.csv")
    rows = _rows(out)
    assert [r["bank_content_id"] for r in rows] == ["1", "2"]
    assert rows[0]["image"] == "1" and rows[0]["k"] == "2"  # path replaced by a stable id


def test_write_results_keeps_paths_when_deanonymised(monkeypatch):
    monkeypatch.setenv("DEANONYMIZE_IMAGE_PATHS", "1")
    results = [{"image": "/data/a.jpg", "threshold": 0.3, "matches": []},
               {"image": "/data/a.jpg", "threshold": 0.3, "matches": [{"bank_content_id": 5, "distance": "0.0"}]}]
    rows = _rows(results_utils.write_results(results, "threshold_test_clip_float_results.csv"))
    assert rows == [{"image": "/data/a.jpg", "threshold": "0.3", "bank_content_id": "5", "distance": "0.0"}]


def test_write_results_pairwise_unwraps_distance_and_drops_missing():
    results = [
        {"image1": "a.jpg", "image2": "b.jpg", "matched": True, "distance": {"distance": "0.05"}},
        {"image1": "a.jpg", "image2": "c.jpg", "matched": False, "distance": None},
    ]
    rows = _rows(results_utils.write_results(results, "pairwise_clip_float_compare.csv"))
    assert len(rows) == 1
    assert rows[0]["distance"] == "0.05" and rows[0]["matched"] == "True"


def test_write_results_names_paths_relative_to_a_root(monkeypatch):
    monkeypatch.setenv("DEANONYMIZE_IMAGE_PATHS", "1")
    results = [{"image1": "/data/imgs/s/a.jpg", "image2": "/data/imgs/b.jpg", "matched": True, "distance": 0.1}]
    rows = _rows(results_utils.write_results(results, "pairwise_clip_float_compare.csv", root="/data/imgs"))
    assert (rows[0]["image1"], rows[0]["image2"]) == ("s/a.jpg", "b.jpg")
    relative = [{"image": "imgs/s/a.jpg", "k": 1, "matches": [{"bank_content_id": 3, "distance": "0.0"}]}]
    rows = _rows(results_utils.write_results(relative, "topk_e.csv", root="./imgs"))
    assert [r["image"] for r in rows] == ["s/a.jpg"]


def test_the_anonymisation_map_keeps_relative_paths_as_given(results_env):
    results_utils.write_results([{"image": "s/a.jpg", "k": 1, "matches": []}], "topk_d.csv")
    stored = json.loads((results_env / "anon.json").read_text())
    assert list(stored) == ["s/a.jpg"]  # not resolved against the working directory


def test_anonymisation_ids_are_stable_across_calls():
    first = results_utils.write_results([{"image": "x.jpg", "k": 1, "matches": [{"bank_content_id": 1, "distance": 0}]}], "topk_a.csv")
    second = results_utils.write_results([{"image": "x.jpg", "k": 1, "matches": [{"bank_content_id": 1, "distance": 0}]}], "topk_b.csv")
    assert _rows(first)[0]["image"] == _rows(second)[0]["image"]


def test_write_results_rejects_non_dict_items_when_anonymising():
    with pytest.raises(TypeError):
        results_utils.write_results(["not a dict"], "topk_c.csv")


def test_decode_clip_hex():
    import numpy as np

    vec = np.array([1.0, -2.0], dtype=np.float32)
    assert results_utils.decode_clip_hex(vec.tobytes().hex()) == [1.0, -2.0]
    assert results_utils.decode_clip_hex("zz") is None


def test_content_id_mapping_supports_a_separate_file_name(results_env):
    results_utils.save_content_id_mapping({"1": "a.jpg"}, "clip_float")
    path = results_utils.save_content_id_mapping({"7": "v.mp4"}, "clip_float", name="content_id_to_frame")
    assert path.name == "content_id_to_frame_clip_float.json"
    assert results_utils.load_content_id_mapping(path.parent, "clip_float", name="content_id_to_frame") == {"7": "v.mp4"}
    # the default name still reads the image mapping, untouched by the other one
    assert results_utils.load_content_id_mapping(path.parent, "clip_float") == {"1": "a.jpg"}


def test_write_results_item_key_names_the_topk_columns():
    results = [{"video": "/data/v1.mp4", "k": 1, "matches": [{"bank_content_id": 3, "distance": "0.2"}]}]
    rows = _rows(results_utils.write_results(results, "topk_test_clip_float_results.csv", item_key="video"))
    assert list(rows[0]) == ["video", "k", "bank_content_id", "distance"]
    assert rows[0]["video"] == "1" and rows[0]["bank_content_id"] == "3"


def test_write_results_item_key_names_the_pairwise_columns():
    results = [{"video1": "v1.mp4", "video2": "v2.mp4", "matched": True, "distance": "0.1"}]
    rows = _rows(results_utils.write_results(results, "pairwise_clip_float_compare.csv", item_key="video"))
    assert list(rows[0]) == ["video1", "video2", "distance", "matched"]
    assert rows[0]["video1"] != rows[0]["video2"]  # distinct anonymised ids, not the raw paths


def test_write_results_leaves_out_matched_when_the_results_have_none():
    results = [{"video1": "v1.mp4", "video2": "v2.mp4", "distance": 0.1}]
    rows = _rows(results_utils.write_results(results, "pairwise_clip_float_compare.csv", item_key="video"))
    assert list(rows[0]) == ["video1", "video2", "distance"]


def test_item_key_only_anonymises_its_own_columns(monkeypatch):
    # with item_key="video" an "image" entry is not a path to anonymise, so it is left alone
    results = [{"video": "v.mp4", "image": "keep-as-is.jpg", "k": 1, "matches": []}]
    store_paths = results_utils._collect_item_paths(results, "video")
    assert store_paths == {"v.mp4"}
    anonymised = results_utils._anonymize_results(results, {"v.mp4": "9"}, "video")
    assert anonymised[0]["video"] == "9" and anonymised[0]["image"] == "keep-as-is.jpg"


def test_missing_anonymised_id_is_an_error():
    with pytest.raises(ValueError):
        results_utils._anonymize_results([{"video": "v.mp4"}], {}, "video")


def test_defaults_are_unchanged_for_the_image_evaluation():
    results = [{"image1": "a.jpg", "image2": "b.jpg", "matched": False, "distance": "0.3"}]
    rows = _rows(results_utils.write_results(results, "pairwise_clip_float_compare.csv"))
    assert list(rows[0]) == ["image1", "image2", "distance", "matched"]


class TestCsvRows:
    def test_rows_round_trip_as_strings(self, tmp_path):
        path = tmp_path / "rows.csv"
        results_utils.write_csv_rows(path, [{"a": 1, "b": "x"}, {"a": 2.5, "b": "y"}])
        assert results_utils.read_csv_rows(path) == [{"a": "1", "b": "x"}, {"a": "2.5", "b": "y"}]

    def test_the_header_is_the_first_rows_keys_in_order(self, tmp_path):
        path = tmp_path / "rows.csv"
        results_utils.write_csv_rows(path, [{"z": 1, "a": 2}])
        assert path.read_text().splitlines()[0] == "z,a"

    def test_no_rows_is_an_error(self, tmp_path):
        with pytest.raises(IndexError):
            results_utils.write_csv_rows(tmp_path / "rows.csv", [])


def test_matched_pairs_are_anonymized_like_the_other_result_files(results_env):
    pairs = [{"image1": "s/a.jpg", "image2": "s/b.jpg", "distance": 0.05, "threshold": 0.1}]
    (row,) = _rows(results_utils.write_matched_pairs(pairs, "threshold_matches_clip_float.csv"))
    ids = json.loads((results_env / "anon.json").read_text())
    assert row == {"query_image": ids["s/a.jpg"], "matched_image": ids["s/b.jpg"], "distance": "0.05", "threshold": "0.1"}


def test_matched_pairs_name_the_images_when_deanonymized(results_env, monkeypatch):
    monkeypatch.setenv("DEANONYMIZE_IMAGE_PATHS", "1")
    pairs = [{"image1": "s/a.jpg", "image2": "s/b.jpg", "distance": 0.05, "threshold": 0.1}]
    (row,) = _rows(results_utils.write_matched_pairs(pairs, "threshold_matches_clip_float.csv"))
    assert (row["query_image"], row["matched_image"]) == ("s/a.jpg", "s/b.jpg")
