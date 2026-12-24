"""Tests for hma.logging_utils and for the names hma.evaluate keeps exposing.

The evaluation suites under hma/tests/ import these names from hma.evaluate,
so moving the code into shared modules must not break those imports.
"""

import json
import logging
import os
import re
import sys

import pytest

from hma import logging_utils
from hma.results_utils import read_csv_rows
from hma.hma_client import HMAClient


@pytest.fixture(autouse=True)
def reset_logging_state():
    logging_utils.logger = None
    logging_utils.log_file = None
    yield
    logging_utils.logger = None
    logging_utils.log_file = None
    logging.getLogger("evaluation").handlers.clear()


def test_get_logger_without_setup_is_silent():
    logger = logging_utils.get_logger()
    assert logger.name == "evaluation"
    assert any(isinstance(h, logging.NullHandler) for h in logger.handlers)
    assert logging_utils.get_log_file() is None


def test_setup_logging_writes_a_log_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    logging_utils.setup_logging("unit")
    logging_utils._log_info("hello from the test")
    log_file = logging_utils.get_log_file()
    assert log_file.parent == tmp_path / "test_run_logs"
    assert log_file.name.startswith("unit_")
    for handler in logging_utils.get_logger().handlers:
        handler.flush()
    assert "hello from the test" in log_file.read_text()


def test_an_error_logged_without_console_goes_to_the_log_file_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    logging_utils.setup_logging("unit")
    logging_utils._log_error("printed elsewhere", console=False)
    logging_utils._log_error("shown on the console")
    for handler in logging_utils.get_logger().handlers:
        handler.flush()
    console = capsys.readouterr().err
    assert "printed elsewhere" not in console and "shown on the console" in console
    assert "printed elsewhere" in logging_utils.get_log_file().read_text()


def test_image_evaluate_still_exposes_what_the_suites_import():
    from hma.image.evaluate import Evaluator, get_logger, _log_debug, _log_info, _log_warning  # noqa: F401

    assert issubclass(Evaluator, HMAClient)
    assert callable(get_logger)
    assert "match_uploaded_files" in Evaluator.__dict__
    # the shared client methods (including the DB reset) are inherited, not redefined
    for name in ("hash_local_content_batch", "create_fresh_database", "cleanup_test_environment"):
        assert hasattr(Evaluator, name)
        assert name not in Evaluator.__dict__


def test_topk_suite_retrieves_the_largest_series_and_the_query_itself(tmp_path, monkeypatch):
    from hma.image.tests.topk_test import default_max_k

    labels = tmp_path / "labels.json"
    labels.write_text('{"A": ["a1", "a2", "a3"], "B": ["b1", "b2"]}')
    monkeypatch.setenv("LABELS_PATH", str(labels))
    assert default_max_k() == 4


def test_topk_suite_without_series_retrieves_a_fixed_depth(image_folder, monkeypatch):
    from hma.image.tests.topk_test import NO_SERIES_MAX_K, default_max_k

    monkeypatch.delenv("LABELS_PATH", raising=False)
    assert default_max_k() == NO_SERIES_MAX_K


class _Evaluator:
    """Uploads return the given content IDs; hashing returns one signal."""

    def __init__(self, content_ids):
        self.content_ids = content_ids

    def upload_files_to_bank(self, files, bank_name):
        return self.content_ids

    def hash_local_content_batch(self, paths, signal_type):
        return [{signal_type: f"sig-of-{paths[0]}"}]


class _UnhashableEvaluator(_Evaluator):
    def hash_local_content_batch(self, paths, signal_type):
        return [{"error": "hasher down"}]


@pytest.fixture
def image_run(tmp_path, monkeypatch):
    from hma.image import evaluate

    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("TEST_RUN_TIMESTAMP", "20260101_000000")
    monkeypatch.setenv("IMAGE_INPUT_DIR", "imgs")
    monkeypatch.setattr(evaluate, "get_image_files", lambda image_dir: ["imgs/a.jpg", "imgs/s/b.jpg"])
    return evaluate


def test_upload_and_wait_waits_for_the_image_uploaded_last(image_run, monkeypatch, tmp_path):
    waited = []
    monkeypatch.setenv("INDEX_WAIT_TIMEOUT", "300")
    monkeypatch.setattr(image_run, "wait_until_found", lambda client, *args: waited.append(args))
    uploaded = {"1": "imgs/a.jpg", "2": "imgs/s/b.jpg"}
    assert image_run.upload_and_wait(_Evaluator(uploaded), "BANK") == ["imgs/a.jpg", "imgs/s/b.jpg"]
    assert waited == [("sig-of-imgs/s/b.jpg", "2", image_run.SIGNAL_TYPE, 300.0)]
    (saved,) = tmp_path.rglob("content_id_to_image_*.json")
    assert json.loads(saved.read_text()) == {"1": "a.jpg", "2": "s/b.jpg"}  # relative to the image folder


def _stops_the_run(image_run, evaluator, capsys, message):
    with pytest.raises(SystemExit) as stopped:
        image_run.upload_and_wait(evaluator, "BANK")
    assert stopped.value.code == 1 and message in capsys.readouterr().out


class _FailingUploads(_Evaluator):
    def upload_files_to_bank(self, files, bank_name):
        raise RuntimeError("1 of 2 uploads failed or returned no content ID, for example imgs/s/b.jpg; see the log.")


def test_upload_and_wait_stops_the_run_when_an_upload_fails(image_run, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(image_run, "wait_until_found", lambda *args: pytest.fail("should not wait"))
    _stops_the_run(image_run, _FailingUploads({}), capsys, "✗ 1 of 2 uploads failed or returned no content ID")
    assert not list(tmp_path.rglob("content_id_to_image_*.json"))  # no empty mapping for the mAP command


def test_upload_and_wait_stops_the_run_without_images(image_run, monkeypatch, capsys):
    monkeypatch.setattr(image_run, "get_image_files", lambda image_dir: [])
    _stops_the_run(image_run, _Evaluator({"1": "imgs/a.jpg"}), capsys, "No images found")


def test_upload_and_wait_stops_the_run_when_hashing_fails(image_run, monkeypatch, capsys):
    monkeypatch.setattr(image_run, "wait_until_found", lambda *args: pytest.fail("should not wait"))
    _stops_the_run(image_run, _UnhashableEvaluator({"1": "imgs/a.jpg"}), capsys, "Could not hash imgs/a.jpg")


def test_upload_and_wait_stops_the_run_when_the_images_are_not_searchable(image_run, monkeypatch, capsys):
    def wait(*args):
        raise TimeoutError("Bank item 1 was not searchable")

    monkeypatch.setattr(image_run, "wait_until_found", wait)
    _stops_the_run(image_run, _Evaluator({"1": "imgs/a.jpg"}), capsys, "not searchable")


def test_map_is_not_written_without_the_content_id_mapping(tmp_path, monkeypatch, capsys):
    from hma.image import evaluate

    labels = tmp_path / "labels.json"
    labels.write_text('{"A": ["a1.jpg", "a2.jpg"]}')
    monkeypatch.setenv("ANON_ID_MAP_FILEPATH", str(tmp_path / "missing.json"))
    (tmp_path / "pairwise_clip_float_compare.csv").write_text(
        "image1,image2,distance,matched\na1.jpg,a2.jpg,0.1,True\n")
    (tmp_path / "topk_test_clip_float_results.csv").write_text(
        "image,k,bank_content_id,distance\na1.jpg,1,2,0.1\n")
    assert evaluate.calculate_metrics(tmp_path, labels) is False
    assert "✗ Cannot read the content ID mapping" in capsys.readouterr().out
    assert not (tmp_path / "map_by_series_clip_float_results.csv").exists()
    assert not (tmp_path / "match_precision_recall_clip_float_results.csv").exists()
    assert (tmp_path / "precision_recall_clip_float_results.csv").exists()  # the other metrics are still written


def test_every_metric_file_is_written_from_the_suites_results(tmp_path, monkeypatch, capsys):
    from hma.image import evaluate

    labels = tmp_path / "labels.json"
    labels.write_text('{"A": ["a1.jpg", "a2.jpg"]}')
    monkeypatch.setenv("ANON_ID_MAP_FILEPATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    (tmp_path / "content_id_to_image_clip_float.json").write_text('{"1": "a1.jpg", "2": "a2.jpg", "3": "b.jpg"}')
    (tmp_path / "pairwise_clip_float_compare.csv").write_text(
        "image1,image2,distance,matched\na1.jpg,a2.jpg,0.1,True\na1.jpg,b.jpg,0.4,False\na2.jpg,b.jpg,0.5,False\n")
    (tmp_path / "topk_test_clip_float_results.csv").write_text(
        "image,k,bank_content_id,distance\na1.jpg,1,2,0.1\na2.jpg,1,1,0.1\n")
    (tmp_path / "threshold_test_clip_float_results.csv").write_text(
        "image,threshold,bank_content_id,distance\na1.jpg,0.1,1,0.0\na1.jpg,0.1,2,0.1\na2.jpg,0.1,3,0.05\n")
    monkeypatch.setenv("THRESHOLD_MAX", "0.1")
    monkeypatch.setenv("THRESHOLD_STEP", "0.1")
    assert evaluate.calculate_metrics(tmp_path, labels) is True
    nothing, row = read_csv_rows(tmp_path / "match_precision_recall_clip_float_results.csv")
    assert nothing["distance"] == "0.0" and nothing["tp"] == "0"  # a configured threshold with no match keeps its row
    assert (row["tp"], row["fp"], row["fn"]) == ("1", "1", "1")  # a1 finds a2; a2 finds b, which is in no series
    assert "d=0.1: precision 0.500, recall 0.500" in capsys.readouterr().out


@pytest.fixture
def image_folder(tmp_path, monkeypatch):
    """A real image folder: a.jpg and s/b.jpg next to an unlabeled image."""
    root = tmp_path / "imgs"
    for name in ("a.jpg", "s/b.jpg", "unlabeled.jpg"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x")
    monkeypatch.setenv("IMAGE_INPUT_DIR", str(root))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("TEST_RUN_TIMESTAMP", "20260101_000000")
    return root


@pytest.mark.parametrize("labels, message", [
    ('{"A": ["a.jpg", "./s/b.jpg"]}', None),
    ('{"A": ["a.jpg", "gone.jpg"]}', "names images that are not in .*imgs \\(paths relative to that folder\\): gone.jpg"),
    ('{"A": ["a.jpg"]}', "Each series needs at least two images: A has 1"),
])
def test_check_labels_needs_every_labeled_image_in_the_folder(image_folder, tmp_path, labels, message):
    from hma.image.evaluate import check_labels

    labels_file = tmp_path / "labels.json"
    labels_file.write_text(labels)
    if message is None:
        check_labels(labels_file, image_folder)
    else:
        with pytest.raises(ValueError, match=message):
            check_labels(labels_file, image_folder)


class _RecordingEvaluator:
    """Records the HMA calls a run makes; the bank can be made to fail."""

    calls = []
    bank_ok = True
    reset_error = None

    def cleanup_test_environment(self):
        self.calls.append("cleanup")
        if self.reset_error:
            raise RuntimeError(self.reset_error)

    def setup_bank(self, bank_name):
        self.calls.append("setup_bank")
        return self.bank_ok


@pytest.fixture
def recording(monkeypatch):
    from hma.image import evaluate

    _RecordingEvaluator.calls = []
    monkeypatch.setattr(_RecordingEvaluator, "bank_ok", True)
    monkeypatch.setattr(_RecordingEvaluator, "reset_error", None)
    monkeypatch.setattr(evaluate, "Evaluator", _RecordingEvaluator)
    monkeypatch.setattr(evaluate, "upload_and_wait", lambda *args: pytest.fail("should not upload"))
    return evaluate


@pytest.mark.parametrize("folder, labels, message", [
    ("nowhere", None, "The image folder .*nowhere does not exist"),
    ("imgs", '{"A": ["a.jpg", "gone.jpg"]}', "Cannot use the labels: .*names images that are not in"),
])
def test_bad_labels_stop_the_run_before_hma_is_touched(
    recording, image_folder, tmp_path, monkeypatch, capsys, folder, labels, message
):
    monkeypatch.delenv("LABELS_PATH", raising=False)
    if labels:
        (tmp_path / "labels.json").write_text(labels)
        monkeypatch.setenv("LABELS_PATH", str(tmp_path / "labels.json"))
    monkeypatch.setenv("IMAGE_INPUT_DIR", str(image_folder.parent / folder))
    with pytest.raises(SystemExit) as stopped:
        recording.run_all_tests()
    captured = capsys.readouterr()
    # Printed once: the log record of the failure goes to the log file only
    assert stopped.value.code == 1 and len(re.findall(message, captured.out + captured.err)) == 1
    assert re.search(f"✗ {message}", captured.out)
    assert _RecordingEvaluator.calls == []


def test_a_run_without_series_writes_the_matches_and_skips_the_metrics(recording, image_folder, monkeypatch, capsys):
    monkeypatch.delenv("LABELS_PATH", raising=False)
    monkeypatch.setattr(recording, "upload_and_wait", lambda *args: _RecordingEvaluator.calls.append("upload"))
    (image_folder.parent / "no_suites").mkdir()
    monkeypatch.setattr(recording, "SUITES_DIR", str(image_folder.parent / "no_suites"))  # so that no HMA is needed
    monkeypatch.setattr(recording, "calculate_metrics", lambda *args: pytest.fail("there is nothing to score"))
    recording.run_all_tests()  # returns, so the exit status is 0
    out = capsys.readouterr().out
    assert recording.NO_SERIES_MESSAGE in out and "No metrics calculated" in out
    assert _RecordingEvaluator.calls == ["cleanup", "setup_bank", "upload"]
    assert "LABELS_PATH" not in os.environ


@pytest.mark.parametrize("eval_mode", ["smoke", "test"])
@pytest.mark.parametrize("failure, value, message, calls", [
    ("bank_ok", False, "✗ Could not set up bank", ["cleanup", "setup_bank"]),
    ("reset_error", "Refusing to clear the database.", "✗ Refusing to clear the database", ["cleanup"]),
])
def test_a_failed_reset_or_bank_stops_the_run(
    recording, image_folder, tmp_path, monkeypatch, capsys, eval_mode, failure, value, message, calls
):
    labels = tmp_path / "labels.json"
    labels.write_text('{"A": ["a.jpg", "s/b.jpg"]}')
    monkeypatch.setenv("LABELS_PATH", str(labels))
    monkeypatch.setenv("EVAL_MODE", eval_mode)
    monkeypatch.setattr(_RecordingEvaluator, failure, value)
    with pytest.raises(SystemExit) as stopped:
        recording.main()
    assert stopped.value.code == 1 and message in capsys.readouterr().out
    assert _RecordingEvaluator.calls == calls


def test_threshold_suite_sweeps_rounded_distances_from_zero(monkeypatch):
    from hma.image.tests.threshold_test import suite_thresholds

    for name in ("THRESHOLD_MAX", "THRESHOLD_STEP"):
        monkeypatch.delenv(name, raising=False)
    assert suite_thresholds("clip_float") == [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    assert suite_thresholds("clip") == [0, 20, 40, 60, 80, 100]
    monkeypatch.setenv("THRESHOLD_STEP", "0")
    with pytest.raises(ValueError, match="step must be positive"):
        suite_thresholds("clip_float")


def test_threshold_suite_writes_each_matched_pair_once(image_folder, monkeypatch):
    from hma.image.tests.threshold_test import write_matches
    from hma.results_utils import get_results_dir, save_content_id_mapping

    monkeypatch.setenv("DEANONYMIZE_IMAGE_PATHS", "1")
    save_content_id_mapping({"1": "a.jpg", "2": "s/b.jpg"}, "clip_float")
    a = str(image_folder / "a.jpg")
    results = [  # as the suite holds them: HMA's distances are strings, and a failed lookup has no matches
        {"image": a, "threshold": 0.1, "matches": [{"bank_content_id": 1, "distance": "0.0"}, {"bank_content_id": 2, "distance": "0.08"}]},
        {"image": a, "threshold": 0.2, "matches": [{"bank_content_id": 2, "distance": "0.07"}]},
        {"image": str(image_folder / "s/b.jpg"), "threshold": 0.1, "error": "lookup failed"},
    ]
    write_matches(results, "clip_float")
    rows = read_csv_rows(get_results_dir() / "threshold_matches_clip_float.csv")
    assert rows == [{"query_image": "a.jpg", "matched_image": "s/b.jpg", "distance": "0.07", "threshold": "0.1"}]


class _SuiteHMA:
    """HMA as the suites see it: s/b.jpg cannot be hashed, and lookups and comparisons fail for unlabeled.jpg."""

    def hash_local_content_batch(self, paths, signal_type, batch_size):
        return [{signal_type: ""} if p.endswith("b.jpg") else {signal_type: p} for p in paths]  # as HMA does

    def match_with_signal_topk(self, signal, k, signal_type):
        if signal.endswith("unlabeled.jpg"):
            raise ConnectionError("lookup down")
        return {"status": "success", "matches": [{"bank_content_id": 1, "distance": "0.0"}]}

    match_with_signal_threshold = match_with_signal_topk

    def compare_hashes(self, hash1, hash2, signal_type):
        if hash2.endswith("unlabeled.jpg"):
            return {"status": "failure", "error": "comparer down"}
        return {"status": "success", "result": [True, 0.0]}


@pytest.mark.parametrize("suite, results, failures, kept", [
    ("topk_test", "topk_test_*", r"10 of 30 top-k lookups failed, for example unlabeled\.jpg at k \d+: the lookup raised",
     {"a.jpg", "c.jpg"}),
    ("threshold_test", "threshold_test_*", r"11 of 33 threshold lookups failed, for example unlabeled\.jpg at threshold",
     {"a.jpg", "c.jpg"}),
    ("pairwise_test", "pairwise_*", r"2 of 3 pairwise comparisons failed, for example \S+ and unlabeled\.jpg: comparer down",
     {("a.jpg", "c.jpg", "True")}),
])
def test_a_suite_writes_its_results_then_names_each_kind_of_failure(image_folder, monkeypatch, suite, results, failures, kept):
    import importlib

    (image_folder / "c.jpg").write_bytes(b"x")
    module = importlib.import_module(f"hma.image.tests.{suite}")
    monkeypatch.setattr(module, "Evaluator", _SuiteHMA)
    monkeypatch.setenv("DEANONYMIZE_IMAGE_PATHS", "1")
    for name in ("LABELS_PATH", "MAX_K", "THRESHOLD_MAX", "THRESHOLD_STEP"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match=rf"^1 of 4 images could not be hashed, for example s/b\.jpg; {failures}"):
        module.main()
    (written,) = (image_folder.parent / "out").rglob(f"{results}.csv")
    rows = read_csv_rows(written)
    if suite == "pairwise_test":  # the failed pairs are left out, and the file keeps its columns
        assert {(r["image1"], r["image2"], r["matched"]) for r in rows} == kept
    else:
        assert {r["image"] for r in rows} == kept


def test_a_suite_that_fails_stops_the_run(recording, image_folder, monkeypatch, capsys):
    import types

    def fail():
        raise RuntimeError("1 of 3 top-k lookups failed")

    monkeypatch.setitem(sys.modules, "tests", types.ModuleType("tests"))
    monkeypatch.setitem(sys.modules, "tests.boom_test", types.SimpleNamespace(main=fail))
    (image_folder.parent / "suites").mkdir()
    (image_folder.parent / "suites" / "boom_test.py").write_text("")
    monkeypatch.setattr(recording, "SUITES_DIR", str(image_folder.parent / "suites"))
    monkeypatch.setattr(recording, "upload_and_wait", lambda *args: None)
    monkeypatch.setattr(recording, "calculate_metrics", lambda *args: pytest.fail("a failed suite is not scored"))
    monkeypatch.delenv("LABELS_PATH", raising=False)
    with pytest.raises(SystemExit) as stopped:
        recording.run_all_tests()
    assert stopped.value.code == 1
    assert "✗ boom_test.py failed: 1 of 3 top-k lookups failed" in capsys.readouterr().out


def test_a_smoke_test_that_cannot_match_a_file_stops_the_run(recording, image_folder, monkeypatch, capsys):
    def match(self, files, signal_type):
        raise RuntimeError("1 of 2 files could not be hashed or looked up, for example a.jpg; see the log.")

    monkeypatch.setenv("EVAL_MODE", "smoke")
    monkeypatch.setattr(recording, "upload_and_wait", lambda *args: ["a.jpg", "s/b.jpg"])
    monkeypatch.setattr(_RecordingEvaluator, "match_uploaded_files", match, raising=False)
    with pytest.raises(SystemExit) as stopped:
        recording.main()
    out = capsys.readouterr().out
    assert stopped.value.code == 1 and "✗ 1 of 2 files could not be hashed or looked up" in out
    assert "Smoke test completed" not in out


def test_smoke_matching_names_the_files_it_could_not_hash_or_look_up(image_folder, monkeypatch):
    from hma.image import evaluate

    class _Response:
        ok, text = False, "lookup down"

    evaluator = evaluate.Evaluator()
    monkeypatch.setattr(evaluator, "hash_local_content_batch",
                        lambda paths, **kwargs: [{}, {"clip_float": "sig"}, {"clip_float": "sig"}])
    monkeypatch.setattr("hma.hma_client.requests.post", lambda *args, **kwargs: _Response())
    files = [str(image_folder / name) for name in ("a.jpg", "s/b.jpg", "unlabeled.jpg")]
    with pytest.raises(RuntimeError, match="3 of 3 files could not be hashed or looked up, for example a.jpg;"):
        evaluator.match_uploaded_files(files, "clip_float")
