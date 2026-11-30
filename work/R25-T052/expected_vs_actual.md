# Expected vs. Actual Evidence — GitHub Issue #7 (R25-T052)

**Target:** `scrap_file.py` (`download(url, filename)`, Lines 9–27)
**Test Suite:** `tests/test_scrap_file.py`
**Command Executed:** `python3 work/R25-T052/check.py`
**Underlying Pytest Command:** `/Users/prateeksingh/.local/bin/uv run --with pytest --with requests pytest --tb=short -v /Users/prateeksingh/Python-1/tests/test_scrap_file.py`

## Summary

- **Collected:** 9 test items
- **Result:** 9 passed in 0.28s (exit code `0`)

## Expected vs. Actual Matrix

| Test Case | Source Line(s) | Literal Input | Independent Expected Output / Behavior | Actual Observed Output / Behavior | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `test_source_lines_establishing_boundaries` | L9–L27 | `scrap_file.py` | Exact lines for signature, `requests.get(..., stream=True, timeout=10)`, `raise_for_status()`, `open(..., "wb")`, `iter_content(chunk_size=8192)`, `if chunk:`, prints, `except RequestException`, and example call. | All 12 line assertions matched. | PASSED |
| `test_module_level_example_call_safe_import` | L26–L27 | `url="https://avatars0.githubusercontent.com/u/29729380?s=400&v=4"`, `filename="avatar.jpg"`, chunks `[b"avatar-bytes"]` | `requests.get` called once with `stream=True, timeout=10`; `tmp_path/avatar.jpg == b"avatar-bytes"`; repo root `avatar.jpg` absent; `stdout == "Successfully downloaded: avatar.jpg\n"`. | Matched; no live network or repo write occurred. | PASSED |
| `test_smallest_successful_transfer_empty_chunks` | L11–L19 | `url="https://example.com/empty.bin"`, `filename="empty.bin"`, chunks `[]` | Return `None`; `empty.bin == b""`; `stdout == "Successfully downloaded: empty.bin\n"`. | Return `None`; `b""` written; exact stdout matched. | PASSED |
| `test_smallest_non_empty_transfer` | L11–L19 | `url="https://example.com/one.bin"`, `filename="one.bin"`, chunks `[b"A"]` | Return `None`; `one.bin == b"A"`; `stdout == "Successfully downloaded: one.bin\n"`. | Return `None`; `b"A"` written; exact stdout matched. | PASSED |
| `test_ordinary_multi_chunk_download` | L11–L19 | `url="https://example.com/data.txt"`, `filename="data.txt"`, chunks `[b"hello ", b"world"]` | Return `None`; `data.txt == b"hello world"`; `stdout == "Successfully downloaded: data.txt\n"`. | Return `None`; `b"hello world"` written; exact stdout matched. | PASSED |
| `test_empty_chunk_filtering` | L15–L17 | `url="https://example.com/filtered.bin"`, `filename="filtered.bin"`, chunks `[b"", b"abc", b""]` | Return `None`; `filtered.bin == b"abc"`; `stdout == "Successfully downloaded: filtered.bin\n"`. | Return `None`; `b"abc"` written; empty chunks skipped. | PASSED |
| `test_overwrite_existing_file` | L14 | Existing `overwrite.bin == b"old"`, chunks `[b"new"]` | Return `None`; `overwrite.bin == b"new"`; `stdout == "Successfully downloaded: overwrite.bin\n"`. | Return `None`; `b"new"` overwrote `b"old"`; exact stdout matched. | PASSED |
| `test_http_error_does_not_open_destination_file` | L12, L21–L22 | `url="https://example.com/missing.bin"`, `filename="missing.bin"`, `HTTPError("404 Client Error")` | Return `None`; `open()` not called; file not created; `stdout == "Download failed: 404 Client Error\n"`. | Return `None`; `open()` not called; exact failure stdout matched. | PASSED |
| `test_timeout_error_does_not_open_destination_file` | L11, L21–L22 | `url="https://example.com/slow.bin"`, `filename="slow.bin"`, `Timeout("Request timed out")` | Return `None`; `open()` not called; file not created; `stdout == "Download failed: Request timed out\n"`. | Return `None`; `open()` not called; exact failure stdout matched. | PASSED |
