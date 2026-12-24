"""Tests for hma.logging_utils and for the names hma.evaluate keeps exposing.

The evaluation suites under hma/tests/ import these names from hma.evaluate,
so moving the code into shared modules must not break those imports.
"""

import logging

import pytest

from hma import logging_utils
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
    monkeypatch.setattr(evaluate, "get_image_files", lambda image_dir: ["a.jpg", "b.jpg"])
    return evaluate


def test_upload_and_wait_waits_for_the_image_uploaded_last(image_run, monkeypatch):
    waited = []
    monkeypatch.setenv("INDEX_WAIT_TIMEOUT", "300")
    monkeypatch.setattr(image_run, "wait_until_found", lambda client, *args: waited.append(args))
    assert image_run.upload_and_wait(_Evaluator({"1": "a.jpg", "2": "b.jpg"}), "BANK") == ["a.jpg", "b.jpg"]
    assert waited == [("sig-of-b.jpg", "2", image_run.SIGNAL_TYPE, 300.0)]


def _stops_the_run(image_run, evaluator, capsys, message):
    with pytest.raises(SystemExit) as stopped:
        image_run.upload_and_wait(evaluator, "BANK")
    assert stopped.value.code == 1 and message in capsys.readouterr().out


def test_upload_and_wait_stops_the_run_without_content_ids(image_run, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(image_run, "wait_until_found", lambda *args: pytest.fail("should not wait"))
    _stops_the_run(image_run, _Evaluator({}), capsys, "No upload returned a content ID")
    assert not list(tmp_path.rglob("content_id_to_image_*.json"))  # no empty mapping for the mAP command


def test_upload_and_wait_stops_the_run_without_images(image_run, monkeypatch, capsys):
    monkeypatch.setattr(image_run, "get_image_files", lambda image_dir: [])
    _stops_the_run(image_run, _Evaluator({"1": "a.jpg"}), capsys, "No images found")


def test_upload_and_wait_stops_the_run_when_hashing_fails(image_run, monkeypatch, capsys):
    monkeypatch.setattr(image_run, "wait_until_found", lambda *args: pytest.fail("should not wait"))
    _stops_the_run(image_run, _UnhashableEvaluator({"1": "a.jpg"}), capsys, "Could not hash a.jpg")


def test_upload_and_wait_stops_the_run_when_the_images_are_not_searchable(image_run, monkeypatch, capsys):
    def wait(*args):
        raise TimeoutError("Bank item 1 was not searchable")

    monkeypatch.setattr(image_run, "wait_until_found", wait)
    _stops_the_run(image_run, _Evaluator({"1": "a.jpg"}), capsys, "not searchable")


def test_map_is_not_written_without_the_content_id_mapping(tmp_path, monkeypatch, capsys):
    from hma.image import evaluate

    labels = tmp_path / "labels.json"
    labels.write_text('{"A": ["resources/a1.jpg", "resources/a2.jpg"]}')
    monkeypatch.setenv("LABELS_PATH", str(labels))
    monkeypatch.setenv("ANON_ID_MAP_FILEPATH", str(tmp_path / "missing.json"))
    (tmp_path / "pairwise_clip_float_compare.csv").write_text(
        "image1,image2,distance,matched\nresources/a1.jpg,resources/a2.jpg,0.1,True\n")
    (tmp_path / "topk_test_clip_float_results.csv").write_text(
        "image,k,bank_content_id,distance\nresources/a1.jpg,1,2,0.1\n")
    evaluate.calculate_metrics(tmp_path)
    assert "✗ Cannot read the content ID mapping" in capsys.readouterr().out
    assert not (tmp_path / "map_by_series_clip_float_results.csv").exists()
