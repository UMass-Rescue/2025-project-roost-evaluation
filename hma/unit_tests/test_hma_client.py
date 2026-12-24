"""Tests for hma.hma_client, mocking the HMA HTTP layer.

These never make real network calls. The live path (a running HMA service) is
exercised by the smoke test and the evaluation suites.
"""

from unittest.mock import MagicMock, patch

import pytest
from requests import RequestException, Timeout

from hma.hma_client import HMAClient, timeout_seconds, wait_until_found


def _response(ok=True, status_code=200, json_data=None, text=""):
    resp = MagicMock()
    resp.ok = ok
    resp.status_code = status_code
    resp.text = text
    if isinstance(json_data, Exception):
        resp.json.side_effect = json_data
    else:
        resp.json.return_value = json_data
    return resp


@pytest.fixture
def client():
    return HMAClient()


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "a.jpg"
    path.write_bytes(b"not-really-a-jpeg")
    return str(path)


@patch("hma.hma_client.requests")
class TestBanks:
    def test_bank_exists_true(self, requests_mock, client):
        requests_mock.get.return_value = _response(ok=True)
        assert client.bank_exists("B") is True

    def test_bank_exists_false_on_404(self, requests_mock, client):
        requests_mock.get.return_value = _response(ok=False, status_code=404)
        assert client.bank_exists("B") is False

    def test_bank_exists_false_on_server_error(self, requests_mock, client):
        requests_mock.get.return_value = _response(ok=False, status_code=500, text="boom")
        assert client.bank_exists("B") is False

    def test_bank_exists_false_on_request_exception(self, requests_mock, client):
        requests_mock.get.side_effect = RequestException("down")
        assert client.bank_exists("B") is False

    def test_create_bank_posts_name(self, requests_mock, client):
        requests_mock.post.return_value = _response(ok=True)
        assert client.create_bank("B") is True
        assert requests_mock.post.call_args.kwargs["json"] == {
            "name": "B",
            "matching_enabled_ratio": 1.0,
        }

    def test_create_bank_failure(self, requests_mock, client):
        requests_mock.post.return_value = _response(ok=False, status_code=403, text="exists")
        assert client.create_bank("B") is False

    def test_setup_bank_creates_when_missing(self, requests_mock, client):
        requests_mock.get.return_value = _response(ok=False, status_code=404)
        requests_mock.post.return_value = _response(ok=True)
        assert client.setup_bank("B") is True

    def test_setup_bank_fails_when_create_fails(self, requests_mock, client):
        requests_mock.get.return_value = _response(ok=False, status_code=404)
        requests_mock.post.return_value = _response(ok=False, status_code=500, text="boom")
        assert client.setup_bank("B") is False

    def test_delete_bank(self, requests_mock, client):
        requests_mock.delete.return_value = _response(ok=True)
        assert client.delete_bank("B") is True
        requests_mock.delete.return_value = _response(ok=False, status_code=404, text="nope")
        assert client.delete_bank("B") is False


@patch("hma.hma_client.requests")
class TestAddAndUpload:
    def test_add_file_extracts_content_id_as_string(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(json_data={"id": 7, "signals": {}}, text="{}")
        result = client.add_file_to_hma_bank(image, "B")
        assert result["status"] == "success"
        assert result["content_id"] == "7"

    def test_add_file_without_json_body_has_no_content_id(self, requests_mock, client, image):
        import json

        requests_mock.post.return_value = _response(
            json_data=json.JSONDecodeError("bad", "", 0), text="<html>"
        )
        result = client.add_file_to_hma_bank(image, "B")
        assert result["status"] == "success"
        assert result["content_id"] is None

    def test_add_file_failure(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(ok=False, status_code=400, text="bad")
        result = client.add_file_to_hma_bank(image, "B")
        assert result["status"] == "failure"

    def test_upload_files_maps_content_ids(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(json_data={"id": 1}, text="{}")
        assert client.upload_files_to_bank([image], "B") == {"1": image}

    @pytest.mark.parametrize("failure", [
        _response(ok=False, status_code=500, text="boom"),
        _response(json_data={"signals": {}}, text="{}"),  # no content ID
    ])
    def test_upload_files_uploads_every_file_then_names_a_failure(self, requests_mock, client, image, tmp_path, failure):
        other, last = tmp_path / "b.jpg", tmp_path / "c.jpg"
        for path in (other, last):
            path.write_bytes(b"x")
        requests_mock.post.side_effect = [_response(json_data={"id": 1}, text="{}"), failure, _response(json_data={"id": 3}, text="{}")]
        with pytest.raises(RuntimeError, match=f"1 of 3 uploads failed or returned no content ID, for example {other}"):
            client.upload_files_to_bank([image, str(other), str(last)], "B")
        assert requests_mock.post.call_count == 3

    def test_upload_files_counts_a_file_it_cannot_read(self, requests_mock, client, image, tmp_path):
        requests_mock.post.return_value = _response(json_data={"id": 1}, text="{}")
        missing = str(tmp_path / "gone.jpg")
        with pytest.raises(RuntimeError, match=f"1 of 2 uploads failed or returned no content ID, for example {missing}"):
            client.upload_files_to_bank([missing, image], "B")
        assert requests_mock.post.call_count == 1  # the readable file is still uploaded


@patch("hma.hma_client.requests")
class TestAddSignal:
    def test_posts_the_signal_and_returns_the_content_id_as_a_string(self, requests_mock, client):
        requests_mock.post.return_value = _response(json_data={"id": 12, "signals": {"clip_float": "ab"}})
        assert client.add_signal_to_bank("B", "clip_float", "ab") == "12"
        call = requests_mock.post.call_args
        assert call.args[0].endswith("/c/bank/B/signal")
        assert call.kwargs["json"] == {"clip_float": "ab"}

    def test_failure_returns_none(self, requests_mock, client):
        requests_mock.post.return_value = _response(ok=False, status_code=400, text="bad signal")
        assert client.add_signal_to_bank("B", "clip_float", "zz") is None

    def test_request_exception_returns_none(self, requests_mock, client):
        requests_mock.post.side_effect = RequestException("down")
        assert client.add_signal_to_bank("B", "clip_float", "ab") is None

    def test_a_response_without_an_id_returns_none(self, requests_mock, client):
        requests_mock.post.return_value = _response(json_data={})
        assert client.add_signal_to_bank("B", "clip_float", "ab") is None


@patch("hma.hma_client.requests")
class TestHashImageBytes:
    def test_returns_one_signal_per_image_in_order(self, requests_mock, client):
        requests_mock.post.return_value = _response(json_data=[{"clip_float": "1"}, {"clip_float": "2"}])
        assert client.hash_image_bytes([b"a", b"b"], "clip_float") == ["1", "2"]
        call = requests_mock.post.call_args
        assert [name for name, _ in call.kwargs["files"]] == ["photo", "photo"]
        assert call.kwargs["params"] == {"signal_type": "clip_float"}

    @pytest.mark.parametrize(
        "response",
        [
            _response(ok=False, status_code=500, text="boom"),
            _response(json_data=[{"clip_float": "1"}]),
            _response(json_data={"clip_float": "1"}),
            _response(json_data=[{"clip_float": "1"}, {"error": "bad image"}]),
        ],
    )
    def test_any_failure_is_an_error(self, requests_mock, client, response):
        requests_mock.post.return_value = response
        with pytest.raises(RuntimeError):
            client.hash_image_bytes([b"a", b"b"], "clip_float")

    def test_request_exception_is_an_error(self, requests_mock, client):
        requests_mock.post.side_effect = RequestException("down")
        with pytest.raises(RuntimeError, match="down"):
            client.hash_image_bytes([b"a"], "clip_float")


@patch("hma.hma_client.requests")
class TestHashing:
    def test_hash_local_content_returns_json(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(json_data={"clip_float": "abcd"})
        assert client.hash_local_content(image) == {"clip_float": "abcd"}

    def test_hash_local_content_reports_http_error(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(ok=False, status_code=500, text="boom")
        result = client.hash_local_content(image)
        assert result["success"] is False
        assert result["status_code"] == 500

    def test_batch_returns_results_in_input_order(self, requests_mock, client, image, tmp_path):
        other = tmp_path / "b.jpg"
        other.write_bytes(b"x")
        requests_mock.post.return_value = _response(
            json_data=[{"clip_float": "1"}, {"clip_float": "2"}]
        )
        assert client.hash_local_content_batch([image, str(other)], signal_type="clip_float") == [
            {"clip_float": "1"},
            {"clip_float": "2"},
        ]
        assert requests_mock.post.call_args.kwargs["params"] == {"signal_type": "clip_float"}

    def test_batch_splits_into_batches(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(json_data=[{"clip_float": "1"}])
        result = client.hash_local_content_batch([image, image, image], batch_size=1)
        assert len(result) == 3
        assert requests_mock.post.call_count == 3

    def test_batch_falls_back_on_unexpected_format(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(json_data={"not": "a list"})
        with patch.object(client, "hash_local_content", return_value={"clip_float": "x"}) as single:
            assert client.hash_local_content_batch([image]) == [{"clip_float": "x"}]
        single.assert_called_once_with(image)

    def test_batch_falls_back_on_http_error(self, requests_mock, client, image):
        requests_mock.post.return_value = _response(ok=False, status_code=500, text="boom")
        with patch.object(client, "hash_local_content", return_value={"clip_float": "x"}):
            assert client.hash_local_content_batch([image]) == [{"clip_float": "x"}]

    def test_batch_falls_back_on_request_exception(self, requests_mock, client, image):
        requests_mock.post.side_effect = RequestException("down")
        with patch.object(client, "hash_local_content", return_value={"clip_float": "x"}):
            assert client.hash_local_content_batch([image]) == [{"clip_float": "x"}]


@patch("hma.hma_client.requests")
class TestMatching:
    def test_topk_success(self, requests_mock, client):
        requests_mock.post.return_value = _response(
            json_data={"matches": [{"bank_content_id": 1, "distance": 0.1}]}
        )
        result = client.match_with_signal_topk("sig", 3, "clip_float")
        assert result["status"] == "success"
        assert result["matches"] == [{"bank_content_id": 1, "distance": 0.1}]
        assert requests_mock.post.call_args.kwargs["json"] == {
            "signal_type": "clip_float",
            "signal": "sig",
            "k": 3,
        }

    def test_threshold_success(self, requests_mock, client):
        requests_mock.post.return_value = _response(json_data={"matches": []})
        result = client.match_with_signal_threshold("sig", 0.2, "clip_float")
        assert result["status"] == "success"
        assert requests_mock.post.call_args.kwargs["json"]["threshold"] == 0.2

    def test_lookup_failure_and_exception(self, requests_mock, client):
        requests_mock.post.return_value = _response(ok=False, status_code=500, text="boom")
        assert client.match_with_signal_topk("sig", 1, "clip_float")["status"] == "failure"
        requests_mock.post.side_effect = RequestException("down")
        assert client.match_with_signal_threshold("sig", 0.1, "clip_float")["status"] == "failure"

    def test_match_local_content_topk_fails_without_hash(self, requests_mock, client, image):
        with patch.object(client, "hash_local_content", return_value={"pdq": "x"}):
            result = client.match_local_content_topk(image, 2, "clip_float")
        assert result["status"] == "failure"
        requests_mock.post.assert_not_called()

    def test_compare_hashes(self, requests_mock, client):
        requests_mock.post.return_value = _response(json_data={"clip_float": [True, {"distance": "0.05"}]})
        assert client.compare_hashes("a", "b", "clip_float") == {
            "status": "success",
            "result": [True, {"distance": "0.05"}],
        }
        requests_mock.post.return_value = _response(ok=False, status_code=400, text="bad")
        assert client.compare_hashes("a", "b", "clip_float")["status"] == "failure"


class TestTestEnvironmentReset:
    @pytest.fixture
    def pg(self, monkeypatch):
        monkeypatch.delenv("POSTGRES_HOST", raising=False)
        monkeypatch.delenv("HMA_ALLOW_DB_RESET", raising=False)
        with patch("hma.hma_client.PSYCOPG2_AVAILABLE", True), patch("hma.hma_client.psycopg2", create=True) as pg:
            pg.connect.return_value.cursor.return_value.rowcount = 0
            yield pg

    def test_create_fresh_database_keeps_content_ids_unique(self, client, pg):
        # A reused content ID could match a stale index entry and end wait_until_found too early
        client.create_fresh_database()
        statements = [c.args[0] for c in pg.connect.return_value.cursor.return_value.execute.call_args_list]
        assert any("bank_id_seq" in s for s in statements)
        assert not any("bank_content_id_seq" in s for s in statements)

    def test_create_fresh_database_needs_psycopg2(self, client):
        with patch("hma.hma_client.PSYCOPG2_AVAILABLE", False), pytest.raises(RuntimeError, match="psycopg2"):
            client.create_fresh_database()

    @pytest.mark.parametrize("host", ["hma-postgresql", "localhost", "127.0.0.1", "::1", "LocalHost"])
    def test_a_local_database_is_cleared(self, client, pg, monkeypatch, host):
        monkeypatch.setenv("POSTGRES_HOST", host)
        client.cleanup_test_environment()
        assert pg.connect.call_args.kwargs["host"] == host

    @pytest.mark.parametrize("allow", [None, "", "0", "true"])
    def test_a_database_elsewhere_is_not_touched(self, client, pg, monkeypatch, allow):
        monkeypatch.setenv("POSTGRES_HOST", "db.example.com")
        if allow is not None:
            monkeypatch.setenv("HMA_ALLOW_DB_RESET", allow)
        with pytest.raises(RuntimeError, match="POSTGRES_HOST=db.example.com.*HMA_ALLOW_DB_RESET=1"):
            client.cleanup_test_environment()
        pg.connect.assert_not_called()

    def test_hma_allow_db_reset_clears_a_database_elsewhere(self, client, pg, monkeypatch):
        monkeypatch.setenv("POSTGRES_HOST", "db.example.com")
        monkeypatch.setenv("HMA_ALLOW_DB_RESET", "1")
        client.cleanup_test_environment()
        assert pg.connect.call_args.kwargs["host"] == "db.example.com"

    def test_a_failed_reset_raises_with_the_reason(self, client, pg):
        pg.connect.side_effect = Exception("connection refused\n\tIs the server running?")
        with pytest.raises(RuntimeError, match="at hma-postgresql:5432: connection refused Is the server running"):
            client.cleanup_test_environment()


class _Lookups:
    """A client whose lookups return the given responses in turn."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def match_with_signal_threshold(self, signal, threshold, signal_type):
        self.calls.append((signal, threshold, signal_type))
        return self.responses.pop(0)


FOUND = {"status": "success", "matches": [{"bank_content_id": 7, "distance": 0.0}]}
STALE = {"status": "success", "matches": [{"bank_content_id": 3, "distance": 0.0}]}


@patch("hma.hma_client.time.sleep")
class TestWaitUntilFound:
    def test_returns_at_once_when_the_item_is_found(self, sleep_mock):
        lookups = _Lookups(FOUND)
        wait_until_found(lookups, "sig", "7")
        assert lookups.calls == [("sig", 0.001, "clip_float")] and not sleep_mock.called

    def test_an_integer_signal_probes_at_distance_zero(self, sleep_mock):
        lookups = _Lookups(FOUND)
        wait_until_found(lookups, "sig", "7", signal_type="clip")
        assert lookups.calls == [("sig", 0, "clip")]

    def test_waits_while_a_stale_index_returns_another_item_or_fails(self, sleep_mock):
        lookups = _Lookups(STALE, {"status": "failure", "error": "busy"}, FOUND)
        wait_until_found(lookups, "sig", "7", interval=5)
        assert len(lookups.calls) == 3 and [c.args for c in sleep_mock.call_args_list] == [(5,), (5,)]

    def test_times_out_when_the_item_never_appears(self, sleep_mock):
        lookups = _Lookups(*[STALE] * 10)
        with patch("hma.hma_client.time.monotonic", side_effect=range(0, 100, 10)):
            with pytest.raises(TimeoutError, match="Bank item 7 was not searchable after 30s; HMA's index has not"):
                wait_until_found(lookups, "sig", "7", timeout=30)

    def test_a_timeout_names_the_last_lookup_error(self, sleep_mock):
        lookups = _Lookups(*[{"status": "failure", "error": "status 501"}] * 10)
        with patch("hma.hma_client.time.monotonic", side_effect=range(0, 100, 10)):
            with pytest.raises(TimeoutError, match="the last lookup failed: status 501"):
                wait_until_found(lookups, "sig", "7", timeout=30)


@pytest.fixture
def default_timeouts(monkeypatch):
    monkeypatch.delenv("HMA_TIMEOUT", raising=False)
    monkeypatch.delenv("HMA_HASH_TIMEOUT", raising=False)


@pytest.mark.usefixtures("default_timeouts")
@patch("hma.hma_client.requests")
class TestTimeouts:
    def test_hashing_calls_wait_longer_than_the_other_calls(self, requests_mock, client, image):
        requests_mock.get.return_value = _response(ok=True)
        requests_mock.post.return_value = _response(json_data=[{"clip_float": "sig"}])
        client.bank_exists("B")
        client.hash_local_content_batch([image])
        assert requests_mock.get.call_args.kwargs["timeout"] == 60
        assert requests_mock.post.call_args.kwargs["timeout"] == 300

    def test_the_settings_change_the_limits(self, requests_mock, client, monkeypatch):
        monkeypatch.setenv("HMA_TIMEOUT", "5")
        monkeypatch.setenv("HMA_HASH_TIMEOUT", "7.5")
        requests_mock.post.return_value = _response(json_data={"matches": []})
        client.match_with_signal_threshold("sig", 0.1, "clip_float")
        assert requests_mock.post.call_args.kwargs["timeout"] == 5
        requests_mock.post.return_value = _response(json_data=[{"clip_float": "sig"}])
        client.hash_image_bytes([b"jpeg"], "clip_float")
        assert requests_mock.post.call_args.kwargs["timeout"] == 7.5

    def test_a_timeout_fails_the_call_and_names_the_setting(self, requests_mock, client):
        requests_mock.post.side_effect = Timeout("read timed out")
        result = client.match_with_signal_topk("sig", 3, "clip_float")
        assert result["status"] == "failure" and "within 60 seconds (HMA_TIMEOUT)" in result["error"]
        with pytest.raises(RuntimeError, match=r"within 300 seconds \(HMA_HASH_TIMEOUT\)"):
            client.hash_image_bytes([b"jpeg"], "clip_float")

    def test_a_batch_that_times_out_is_not_hashed_again_file_by_file(self, requests_mock, client, image):
        requests_mock.post.side_effect = Timeout("read timed out")
        results = client.hash_local_content_batch([image, image])
        assert requests_mock.post.call_count == 1
        assert [r["success"] for r in results] == [False, False] and "HMA_HASH_TIMEOUT" in results[0]["error"]


@pytest.mark.parametrize("value", ["0", "-1", "soon"])
def test_a_timeout_setting_must_be_a_positive_number(monkeypatch, value):
    monkeypatch.setenv("HMA_TIMEOUT", value)
    with pytest.raises(ValueError, match="HMA_TIMEOUT must be a positive number of seconds"):
        timeout_seconds("HMA_TIMEOUT")
