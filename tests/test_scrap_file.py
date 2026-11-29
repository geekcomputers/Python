"""Boundary and contract tests for download() in scrap_file.py (Issue #7 / R25-T052)."""

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scrap_file.py"
EXAMPLE_URL = "https://avatars0.githubusercontent.com/u/29729380?s=400&v=4"


def _make_mock_response(chunks: list[bytes], status_error: Exception | None = None) -> MagicMock:
    """Create a context-managed mock requests.Response."""
    response = MagicMock()
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    if status_error is not None:
        response.raise_for_status.side_effect = status_error
    else:
        response.raise_for_status.return_value = None
    response.iter_content.return_value = iter(chunks)
    return response


@pytest.fixture
def scrap_file_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Safely import scrap_file with mocked requests.get and an isolated working directory."""
    monkeypatch.chdir(tmp_path)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    init_response = _make_mock_response([b"init"])
    with patch("requests.get", return_value=init_response):
        sys.modules.pop("scrap_file", None)
        module = importlib.import_module("scrap_file")
    return module


def test_source_lines_establishing_boundaries() -> None:
    """Verify exact source line numbers in scrap_file.py establishing each boundary precondition."""
    lines = SCRIPT_PATH.read_text(encoding="utf-8").splitlines()
    assert lines[8].strip() == "def download(url, filename):"
    assert lines[10].strip() == "with requests.get(url, stream=True, timeout=10) as response:"
    assert "response.raise_for_status()" in lines[11]
    assert lines[13].strip() == 'with open(filename, "wb") as file:'
    assert lines[14].strip() == "for chunk in response.iter_content(chunk_size=8192):"
    assert lines[15].strip() == "if chunk:"
    assert lines[16].strip() == "file.write(chunk)"
    assert lines[18].strip() == 'print(f"Successfully downloaded: {filename}")'
    assert lines[20].strip() == "except requests.exceptions.RequestException as e:"
    assert lines[21].strip() == 'print(f"Download failed: {e}")'
    assert lines[25].strip() == f'url = "{EXAMPLE_URL}"'
    assert lines[26].strip() == 'download(url, "avatar.jpg")'


def test_module_level_example_call_safe_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 26-27: module-level example call runs safely when requests.get and cwd are isolated."""
    monkeypatch.chdir(tmp_path)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    mock_response = _make_mock_response([b"avatar-bytes"])
    with patch("requests.get", return_value=mock_response) as mock_get:
        sys.modules.pop("scrap_file", None)
        importlib.import_module("scrap_file")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with(EXAMPLE_URL, stream=True, timeout=10)
    mock_response.raise_for_status.assert_called_once_with()
    mock_response.iter_content.assert_called_once_with(chunk_size=8192)
    assert (tmp_path / "avatar.jpg").read_bytes() == b"avatar-bytes"
    assert not (REPO_ROOT / "avatar.jpg").exists()
    assert captured.out == "Successfully downloaded: avatar.jpg\n"


def test_smallest_successful_transfer_empty_chunks(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 11-19: empty chunk stream creates a 0-byte file, prints success, and returns None."""
    mock_response = _make_mock_response([])
    with patch("requests.get", return_value=mock_response) as mock_get:
        result = scrap_file_module.download("https://example.com/empty.bin", "empty.bin")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/empty.bin", stream=True, timeout=10)
    mock_response.raise_for_status.assert_called_once_with()
    mock_response.iter_content.assert_called_once_with(chunk_size=8192)
    assert result is None
    assert (tmp_path / "empty.bin").read_bytes() == b""
    assert captured.out == "Successfully downloaded: empty.bin\n"


def test_smallest_non_empty_transfer(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 11-19: single 1-byte chunk writes exact byte, prints success, and returns None."""
    mock_response = _make_mock_response([b"A"])
    with patch("requests.get", return_value=mock_response) as mock_get:
        result = scrap_file_module.download("https://example.com/one.bin", "one.bin")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/one.bin", stream=True, timeout=10)
    mock_response.raise_for_status.assert_called_once_with()
    mock_response.iter_content.assert_called_once_with(chunk_size=8192)
    assert result is None
    assert (tmp_path / "one.bin").read_bytes() == b"A"
    assert captured.out == "Successfully downloaded: one.bin\n"


def test_ordinary_multi_chunk_download(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 11-19: multi-chunk stream writes concatenated bytes in order and returns None."""
    mock_response = _make_mock_response([b"hello ", b"world"])
    with patch("requests.get", return_value=mock_response) as mock_get:
        result = scrap_file_module.download("https://example.com/data.txt", "data.txt")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/data.txt", stream=True, timeout=10)
    mock_response.raise_for_status.assert_called_once_with()
    mock_response.iter_content.assert_called_once_with(chunk_size=8192)
    assert result is None
    assert (tmp_path / "data.txt").read_bytes() == b"hello world"
    assert captured.out == "Successfully downloaded: data.txt\n"


def test_empty_chunk_filtering(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 15-17: `if chunk:` filters out empty chunks while writing non-empty chunks."""
    mock_response = _make_mock_response([b"", b"abc", b""])
    with patch("requests.get", return_value=mock_response) as mock_get:
        result = scrap_file_module.download("https://example.com/filtered.bin", "filtered.bin")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/filtered.bin", stream=True, timeout=10)
    mock_response.iter_content.assert_called_once_with(chunk_size=8192)
    assert result is None
    assert (tmp_path / "filtered.bin").read_bytes() == b"abc"
    assert captured.out == "Successfully downloaded: filtered.bin\n"


def test_overwrite_existing_file(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Line 14: `open(filename, 'wb')` truncates and overwrites existing destination file."""
    target = tmp_path / "overwrite.bin"
    target.write_bytes(b"old")

    mock_response = _make_mock_response([b"new"])
    with patch("requests.get", return_value=mock_response) as mock_get:
        result = scrap_file_module.download("https://example.com/overwrite.bin", "overwrite.bin")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/overwrite.bin", stream=True, timeout=10)
    mock_response.iter_content.assert_called_once_with(chunk_size=8192)
    assert result is None
    assert target.read_bytes() == b"new"
    assert captured.out == "Successfully downloaded: overwrite.bin\n"


def test_http_error_does_not_open_destination_file(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 12, 21-22: HTTPError from raise_for_status() is caught before open() and prints failure."""
    mock_response = _make_mock_response(
        [b"should-not-write"],
        status_error=requests.exceptions.HTTPError("404 Client Error"),
    )
    with (
        patch("requests.get", return_value=mock_response) as mock_get,
        patch("builtins.open") as mock_open_call,
    ):
        result = scrap_file_module.download("https://example.com/missing.bin", "missing.bin")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/missing.bin", stream=True, timeout=10)
    mock_response.raise_for_status.assert_called_once_with()
    mock_open_call.assert_not_called()
    assert not (tmp_path / "missing.bin").exists()
    assert result is None
    assert captured.out == "Download failed: 404 Client Error\n"


def test_timeout_error_does_not_open_destination_file(
    scrap_file_module,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Lines 11, 21-22: Timeout from requests.get() is caught before open() and prints failure."""
    with (
        patch(
            "requests.get",
            side_effect=requests.exceptions.Timeout("Request timed out"),
        ) as mock_get,
        patch("builtins.open") as mock_open_call,
    ):
        result = scrap_file_module.download("https://example.com/slow.bin", "slow.bin")

    captured = capsys.readouterr()
    mock_get.assert_called_once_with("https://example.com/slow.bin", stream=True, timeout=10)
    mock_open_call.assert_not_called()
    assert not (tmp_path / "slow.bin").exists()
    assert result is None
    assert captured.out == "Download failed: Request timed out\n"
