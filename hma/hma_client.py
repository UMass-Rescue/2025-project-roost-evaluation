import os
import json
import time
import traceback
import requests
from requests import RequestException, Timeout
from hma.logging_utils import _log_debug, _log_info, _log_warning, _log_error

# Try to import psycopg2 for database access (optional)
try:
    import psycopg2
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False

hma_host = os.getenv("HMA_HOST", "host.docker.internal")
hma_port = os.getenv("HMA_PORT", "5005")
hma_app_url = f"http://{hma_host}:{hma_port}"
hash_url = hma_app_url +  "/h/hash"
hash_batch_url = hma_app_url + "/h/hash/batch"
match_url = hma_app_url + "/m/lookup"
match_url_topk = hma_app_url + "/m/lookup_topk"
match_url_threshold = hma_app_url + "/m/lookup_threshold"

# Database hosts that the reset clears without HMA_ALLOW_DB_RESET=1: this machine and the Docker Compose service
LOCAL_DB_HOSTS = {"localhost", "127.0.0.1", "::1", "hma-postgresql"}


# Seconds to wait for HMA's answer to one request: calls that hash images, which take longest on CPU, get the
# HMA_HASH_TIMEOUT limit, all other calls the HMA_TIMEOUT limit
TIMEOUT_DEFAULTS = {"HMA_TIMEOUT": 60.0, "HMA_HASH_TIMEOUT": 300.0}


def timeout_seconds(setting: str) -> float:
    """The limit that setting (HMA_TIMEOUT or HMA_HASH_TIMEOUT) gives, in seconds; ValueError unless a positive number."""
    value = os.getenv(setting, "").strip() or TIMEOUT_DEFAULTS[setting]
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if seconds <= 0:
        raise ValueError(f"{setting} must be a positive number of seconds, not {value!r}.")
    return seconds


def hma_request(method: str, url: str, hashing: bool = False, **kwargs):
    """Send one request to HMA (method get, post or delete) with its time limit.

    On a timeout, raises requests.Timeout with a message that names the setting that gave the limit.
    """
    setting = "HMA_HASH_TIMEOUT" if hashing else "HMA_TIMEOUT"
    seconds = timeout_seconds(setting)
    try:
        return getattr(requests, method)(url, timeout=seconds, **kwargs)
    except Timeout as e:
        raise Timeout(f"HMA did not answer {url} within {seconds:g} seconds ({setting}).") from e


# The largest distance of a signal to itself: clip_float distances carry rounding error, clip distances are integers
SELF_MATCH_THRESHOLD = {"clip_float": 0.001}


def wait_until_found(
    client,
    signal: str,
    content_id: str,
    signal_type: str = "clip_float",
    timeout: float = 180.0,
    interval: float = 2.0,
) -> None:
    """Block until a lookup of signal returns content_id, the item added last; raise TimeoutError after timeout seconds.

    HMA rebuilds its whole index at once and content IDs are never reused, so every earlier item is then searchable too.
    """
    threshold = SELF_MATCH_THRESHOLD.get(signal_type, 0)
    deadline = time.monotonic() + timeout
    while True:
        response = client.match_with_signal_threshold(signal, threshold, signal_type)
        if response.get("status") == "success":
            if any(str(m["bank_content_id"]) == content_id for m in response["matches"]):
                return
            last = "HMA's index has not caught up"
        else:
            last = f"the last lookup failed: {response.get('error')}"
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Bank item {content_id} was not searchable after {timeout:.0f}s; {last}.")
        time.sleep(interval)


class HMAClient:
    """HTTP calls to a running HMA service and test-environment reset, shared by the image and video evaluations."""

    def bank_exists(self,bank_name: str) -> bool:
        """Check if a bank exists by making API call to HMA."""
        try:
            response = hma_request("get", f"{hma_app_url}/c/bank/{bank_name}")
            if response.ok:
                _log_debug(f"Bank {bank_name} exists")
                return True
            elif response.status_code == 404:
                _log_debug(f"Bank {bank_name} does not exist")
                return False
            else:
                _log_error(f"Failed to check bank existence: {response.status_code} - {response.text}")
                return False

        except RequestException as e:
            _log_error(f"Request exception while checking bank existence: {str(e)}")
            return False


    def create_bank(self, bank_name: str) :
        """
        Create a new bank.
        Returns True if bank was created successfully, False otherwise.
        """
        try:
            create_response = hma_request(
                "post",
                f"{hma_app_url}/c/banks",
                json={
                    "name": bank_name,
                    "matching_enabled_ratio": 1.0
                }
            )
            if create_response.ok:
                _log_info(f"Successfully created bank {bank_name}")
                return True
            else:
                _log_error(f"Failed to create bank: {create_response.status_code} - {create_response.text}")
                return False

        except RequestException as e:
            _log_error(f"Request exception while creating bank: {str(e)}")
            return False


    def add_file_to_hma_bank(self, file_path: str, bank_name: str):
        """Add a file to the HMA bank and store its hash. Returns content_id if successful."""
        try:
            filename = os.path.basename(file_path)
            _log_debug(f"Adding {filename} to HMA bank and storing hash...")

            with open(file_path, 'rb') as f:
                files = {'photo': (filename, f)}
                response = hma_request("post", f"{hma_app_url}/c/bank/{bank_name}/content", hashing=True, files=files)
                if response.ok:
                    _log_debug(f"Successfully added {filename} to bank {bank_name}")
                    # Try to parse JSON response to extract content_id
                    content_id = None
                    try:
                        response_json = response.json()
                        # Content ID might be in different fields depending on API response format
                        content_id = response_json.get('id') or response_json.get('content_id') or response_json.get('bank_content_id')
                        if content_id is not None:
                            content_id = str(content_id)
                    except (json.JSONDecodeError, AttributeError):
                        # If response is not JSON or doesn't have expected fields, log it
                        _log_debug(f"Could not parse content_id from response: {response.text[:200]}")

                    return {
                        'status': 'success',
                        'response': response.text,
                        'content_id': content_id
                    }
                else:
                    _log_error(f"Failed to add {filename} to bank {bank_name}: {response.status_code} - {response.text}")
                    return {'status': 'failure', 'response': f"Failed for {filename}: {response.status_code} - {response.text}"}
        except RequestException as e:
            _log_error(f"Request exception while adding file to bank: {str(e)}")
            return {'status': 'failure', 'response': f"Request failed for {filename}: {e}"}
        except OSError as e:
            _log_error(f"Could not read {file_path}: {e}")
            return {'status': 'failure', 'response': f"Could not read {file_path}: {e}"}


    def hash_local_content(self, file_path: str) -> dict:
        filename = os.path.basename(file_path)
        with open(file_path, 'rb') as f:
            files = {'photo': (filename, f)}
            try:
                response = hma_request("post", hash_url, hashing=True, files=files)
                if response.ok:
                    return response.json()
                else:
                    return {
                        'success': False,
                        'status_code': response.status_code,
                        'error': response.text
                    }
            except RequestException as e:
                return {
                    'success': False,
                    'status_code': 500,
                    'error': str(e)
                }

    def hash_local_content_batch(self, file_paths: list, signal_type: str = None, batch_size: int = 32) -> list:
        """Hash multiple files via /h/hash/batch. Returns list of hash dicts in input order.

        Falls back to individual hashing if the batch request fails.
        """
        all_results = []
        for i in range(0, len(file_paths), batch_size):
            batch = file_paths[i:i + batch_size]
            file_handles = []
            try:
                files_payload = []
                for fp in batch:
                    fh = open(fp, 'rb')
                    file_handles.append(fh)
                    files_payload.append(('photo', (os.path.basename(fp), fh)))

                params = {}
                if signal_type:
                    params['signal_type'] = signal_type

                response = hma_request("post", hash_batch_url, hashing=True, files=files_payload, params=params)
                if response.ok:
                    batch_results = response.json()
                    if isinstance(batch_results, list) and len(batch_results) == len(batch):
                        all_results.extend(batch_results)
                    else:
                        _log_warning("Batch hash returned unexpected format, falling back to individual hashing")
                        for fp in batch:
                            all_results.append(self.hash_local_content(fp))
                else:
                    _log_warning(f"Batch hash failed ({response.status_code}), falling back to individual hashing")
                    for fp in batch:
                        all_results.append(self.hash_local_content(fp))
            except Timeout as e:
                # HMA is still hashing the abandoned batch, so hashing its files one by one would only wait again
                _log_warning(f"Batch hash timed out: {e}")
                all_results.extend({'success': False, 'status_code': 500, 'error': str(e)} for _ in batch)
            except RequestException as e:
                _log_warning(f"Batch hash request exception: {e}, falling back to individual hashing")
                for fp in batch:
                    all_results.append(self.hash_local_content(fp))
            finally:
                for fh in file_handles:
                    fh.close()
        return all_results

    def hash_image_bytes(self, images: list[bytes], signal_type: str) -> list[str]:
        """Hash in-memory images (JPEG or PNG bytes) in one /h/hash/batch request.

        Returns one signal string per image, in input order. Raises RuntimeError on any failure,
        because a caller that needs every hash cannot carry on without one.
        """
        files = [("photo", (f"{i}.jpg", image)) for i, image in enumerate(images)]
        try:
            response = hma_request("post", hash_batch_url, hashing=True, files=files, params={"signal_type": signal_type})
        except RequestException as e:
            raise RuntimeError(f"Hashing request failed: {e}") from e
        if not response.ok:
            raise RuntimeError(f"Hashing failed: {response.status_code} - {response.text[:200]}")
        results = response.json()
        if not isinstance(results, list) or len(results) != len(images):
            raise RuntimeError(f"Hashing returned an unexpected response for {len(images)} images")
        signals = []
        for result in results:
            if not isinstance(result, dict) or signal_type not in result:
                raise RuntimeError(f"Hashing returned no {signal_type} signal: {str(result)[:200]}")
            signals.append(result[signal_type])
        return signals

    def add_signal_to_bank(self, bank_name: str, signal_type: str, signal: str) -> str | None:
        """Add an already computed signal to a bank. Returns the new bank content id, or None on failure."""
        try:
            response = hma_request("post", f"{hma_app_url}/c/bank/{bank_name}/signal", json={signal_type: signal})
        except RequestException as e:
            _log_error(f"Request exception while adding a signal to bank {bank_name}: {e}")
            return None
        if not response.ok:
            _log_error(f"Failed to add a signal to bank {bank_name}: {response.status_code} - {response.text}")
            return None
        content_id = response.json().get("id")
        return None if content_id is None else str(content_id)

    def match_with_signal_topk(self, signal: str, k: int, signal_type: str) -> dict:
        """Look up top-k matches using a pre-computed hash signal."""
        data = {
            'signal_type': signal_type,
            'signal': signal,
            'k': k
        }
        try:
            response = hma_request("post", match_url_topk, json=data)
            if response.ok:
                result = response.json()
                return {
                    'status': 'success',
                    'matches': result.get("matches", []),
                    'signal_type': signal_type,
                    'signal': signal
                }
            else:
                _log_debug(f"API request failed: {response.status_code} - {response.text}")
                return {
                    'status': 'failure',
                    'error': f'API request failed with status {response.status_code}',
                    'response': response.text
                }
        except RequestException as e:
            _log_debug(f"Request exception: {str(e)}")
            return {'status': 'failure', 'error': str(e)}

    def match_with_signal_threshold(self, signal: str, threshold, signal_type: str) -> dict:
        """Look up matches within a threshold using a pre-computed hash signal."""
        data = {
            'signal_type': signal_type,
            'signal': signal,
            'threshold': threshold
        }
        try:
            response = hma_request("post", match_url_threshold, json=data)
            if response.ok:
                result = response.json()
                return {
                    'status': 'success',
                    'matches': result.get("matches", []),
                    'signal_type': signal_type,
                    'signal': signal
                }
            else:
                _log_debug(f"API request failed: {response.status_code} - {response.text}")
                return {
                    'status': 'failure',
                    'error': f'API request failed with status {response.status_code}',
                    'response': response.text
                }
        except RequestException as e:
            _log_debug(f"Request exception: {str(e)}")
            return {'status': 'failure', 'error': str(e)}

    def match_local_content(self, file_path: str, signal_type: str) -> dict:
        hasher_resp = self.hash_local_content(file_path)
        # signal_type defaults to 'clip_float'

        # Check if hash was successful and contains the signal type
        if not isinstance(hasher_resp, dict) or signal_type not in hasher_resp:
            return {
                'status': 'failure',
                'error': f'Failed to get {signal_type} hash',
                'response': str(hasher_resp)
            }

        signal = hasher_resp[signal_type]
        data = {
            'signal_type': signal_type,
            'signal': signal
        }

        try:
            response = hma_request("post", f"{match_url}", json=data)
            if response.ok:
                result = response.json()
                #print(json.dumps(result, indent=2))

                return {
                    'status': 'success',
                    'matches': result,  # List of matches with bank_content_id, distance, and bank_name
                    'signal_type': signal_type,
                    'signal': signal
                }
            else:
                _log_debug(f"API request failed: {response.status_code} - {response.text}")
                return {
                    'status': 'failure',
                    'error': f'API request failed with status {response.status_code}',
                    'response': response.text
                }

        except RequestException as e:
            _log_debug(f"Request exception: {str(e)}")
            return {'status': 'failure', 'error': str(e)}

    def match_local_content_topk(self, file_path: str, k: int, signal_type: str) -> dict:
        hasher_resp = self.hash_local_content(file_path)
        # signal_type defaults to 'clip_float'

        # Check if hash was successful and contains the signal type
        if not isinstance(hasher_resp, dict) or signal_type not in hasher_resp:
            return {
                'status': 'failure',
                'error': f'Failed to get {signal_type} hash',
                'response': str(hasher_resp)
            }

        signal = hasher_resp[signal_type]
        data = {
            'signal_type': signal_type,
            'signal': signal,
            'k': k
        }

        try:
            response = hma_request("post", f"{match_url_topk}", json=data)
            if response.ok:
                result = response.json()
                return {
                    'status': 'success',
                    'matches': result.get("matches", []),
                    'signal_type': signal_type,
                    'signal': signal
                }
            else:
                _log_debug(f"API request failed: {response.status_code} - {response.text}")
                return {
                    'status': 'failure',
                    'error': f'API request failed with status {response.status_code}',
                    'response': response.text
                }

        except RequestException as e:
            _log_debug(f"Request exception: {str(e)}")
            return {'status': 'failure', 'error': str(e)}

    def match_local_content_threshold(self, file_path: str, threshold: int | float, signal_type: str) -> dict:
        hasher_resp = self.hash_local_content(file_path)
        # signal_type defaults to 'clip_float' (float thresholds)

        # Check if hash was successful and contains the signal type
        if not isinstance(hasher_resp, dict) or signal_type not in hasher_resp:
            return {
                'status': 'failure',
                'error': f'Failed to get {signal_type} hash',
                'response': str(hasher_resp)
            }

        signal = hasher_resp[signal_type]
        data = {
            'signal_type': signal_type,
            'signal': signal,
            'threshold': threshold
        }

        try:
            response = hma_request("post", f"{match_url_threshold}", json=data)
            if response.ok:
                result = response.json()
                return {
                    'status': 'success',
                    'matches': result.get("matches", []),
                    'signal_type': signal_type,
                    'signal': signal
                }
            else:
                _log_debug(f"API request failed: {response.status_code} - {response.text}")
                return {
                    'status': 'failure',
                    'error': f'API request failed with status {response.status_code}',
                    'response': response.text
                }

        except RequestException as e:
            _log_debug(f"Request exception: {str(e)}")
            return {'status': 'failure', 'error': str(e)}

    def setup_bank(self, bank_name):
        """Ensure the bank exists, create if not."""
        if not self.bank_exists(bank_name):
            if not self.create_bank(bank_name):
                _log_error(f"Failed to create bank {bank_name}.", console=False)  # the caller reports it
                return False
        return True

    def delete_bank(self, bank_name):
        """Delete a bank from HMA."""
        try:
            response = hma_request("delete", f"{hma_app_url}/c/bank/{bank_name}")
            if response.ok:
                _log_info(f"Deleted bank {bank_name}")
                return True
            else:
                _log_warning(f"Failed to delete bank {bank_name}: {response.status_code} - {response.text}")
                return False
        except RequestException as e:
            _log_error(f"Request exception while deleting bank: {str(e)}")
            return False

    def upload_files_to_bank(self, files_to_send, bank_name):
        """Upload every file to the bank and return the mapping content_id -> file path.

        Raises RuntimeError after the last upload when any upload failed or returned no content ID; the log names
        each one.
        """
        content_id_to_image = {}
        failed = []
        for file_path in files_to_send:
            result = self.add_file_to_hma_bank(file_path, bank_name)
            _log_debug(result['response'])
            if result.get('status') == 'success' and result.get('content_id'):
                content_id_to_image[result['content_id']] = str(file_path)
            else:
                failed.append(str(file_path))
                if result.get('status') == 'success':  # add_file_to_hma_bank logs a failed upload itself
                    _log_debug(f"Upload of {file_path} returned no content ID")
        if failed:
            raise RuntimeError(
                f"{len(failed)} of {len(files_to_send)} uploads failed or returned no content ID, "
                f"for example {failed[0]}; see the log."
            )
        _log_info(f"Successfully captured content_id for all {len(files_to_send)} uploads.")
        return content_id_to_image

    def compare_hashes(self, hash1, hash2, signal_type: str) -> dict:
        url = f"{hma_app_url}/m/compare"
        headers = {"Content-Type": "application/json"}
        data = {
            signal_type: [hash1, hash2]
        }

        try:
            response = hma_request("post", url, headers=headers, json=data)
            if response.ok:
                return {
                    "status": "success",
                    "result": response.json().get(signal_type)
                }
            else:
                return {
                    "status": "failure",
                    "error": response.text,
                    "code": response.status_code
                }
        except RequestException as e:
            return {"status": "failure", "error": str(e)}

    def create_fresh_database(self):
        """Delete all of HMA's data: every table and the PostgreSQL large objects that hold the indexes.

        Raises RuntimeError when the database is not local (unless HMA_ALLOW_DB_RESET=1) or cannot be cleared.
        """
        if not PSYCOPG2_AVAILABLE:
            raise RuntimeError("Cannot clear HMA's database: psycopg2 is not installed.")

        db_host = os.getenv("POSTGRES_HOST", "hma-postgresql").strip()
        db_port = os.getenv("POSTGRES_PORT", "5432")
        db_user = os.getenv("POSTGRES_USER", "postgres")
        db_password = os.getenv("POSTGRES_PASSWORD", "postgres")
        db_name = os.getenv("POSTGRES_DB", "media_match")
        if db_host.lower() not in LOCAL_DB_HOSTS and os.getenv("HMA_ALLOW_DB_RESET", "").strip() != "1":
            raise RuntimeError(
                f"Refusing to clear the database at POSTGRES_HOST={db_host}: a run clears it only when the host is "
                "localhost, 127.0.0.1, ::1 or hma-postgresql, because each run deletes all of HMA's data. "
                "Set HMA_ALLOW_DB_RESET=1 to clear it."
            )

        try:
            _log_info("Clearing all data from database...")
            
            def clear_all_data():
                """Helper to clear all data and large objects"""
                conn = psycopg2.connect(
                    host=db_host,
                    port=db_port,
                    user=db_user,
                    password=db_password,
                    dbname=db_name,
                    connect_timeout=10
                )
                conn.autocommit = True
                cur = conn.cursor()
                
                # Delete all exchange data, banks, and related content
                # Order matters due to foreign key constraints
                cur.execute("DELETE FROM bank_content;")
                bank_content_count = cur.rowcount
                cur.execute("DELETE FROM content_signal;")
                content_signal_count = cur.rowcount
                cur.execute("DELETE FROM signal_index;")
                signal_index_count = cur.rowcount
                cur.execute("DELETE FROM exchange_data;")
                exchange_data_count = cur.rowcount
                cur.execute("DELETE FROM bank;")
                bank_count = cur.rowcount
                cur.execute("DELETE FROM exchange_fetch_status;")
                exchange_fetch_status_count = cur.rowcount
                
                # Clear PostgreSQL large objects (where HMA stores indexes)
                cur.execute("SELECT lo_unlink(oid) FROM pg_largeobject_metadata;")
                large_object_count = cur.rowcount
                
                # Reset the sequences so IDs start from 1, except content IDs, which stay unique across
                # runs so that a stale index entry never shares an ID with a new upload
                sequences = [
                    'bank_id_seq',
                    'exchange_data_id_seq',
                    'exchange_id_seq',
                    'exchange_api_config_id_seq',
                    'signal_index_id_seq',
                    'signal_type_override_id_seq'
                ]
                for seq in sequences:
                    cur.execute(f"SELECT setval('{seq}', 1, false);")
                
                cur.close()
                conn.close()
                
                return {
                    'bank_content': bank_content_count,
                    'content_signal': content_signal_count,
                    'signal_index': signal_index_count,
                    'exchange_data': exchange_data_count,
                    'bank': bank_count,
                    'exchange_fetch_status': exchange_fetch_status_count,
                    'large_objects': large_object_count
                }
            
            # Clear data multiple times to catch any auto-fetched data
            # HMA has TASK_FETCHER enabled, which auto-fetches data from exchanges
            for attempt in range(3):
                if attempt > 0:
                    time.sleep(2)  # Wait for fetcher to potentially add more data
                deleted_counts = clear_all_data()
                if attempt == 0:
                    _log_info(f"Cleared: {deleted_counts}")
                elif sum(deleted_counts.values()) > 0:
                    _log_info(f"Additional data cleared: {deleted_counts}")
                else:
                    break  # No more data to clear
            
            _log_info("✓ Database cleared successfully")

        except Exception as e:
            _log_error(traceback.format_exc(), console=False)
            raise RuntimeError(f"Could not clear HMA's database at {db_host}:{db_port}: {' '.join(str(e).split())}") from e

    def cleanup_test_environment(self) -> None:
        """Clear all of HMA's database data, so that no banks or indexes remain from earlier runs.

        Raises RuntimeError, with the reason, when the database is not cleared.
        """
        _log_info("Cleaning up test environment...")
        self.create_fresh_database()
