"""Focused test runner for GitHub Issue #7 (R25-T052)."""

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_FILE = REPO_ROOT / "tests" / "test_scrap_file.py"


def build_pytest_command() -> list[str]:
    """Build the focused pytest command using the repository's documented flags."""
    pytest_args = ["--tb=short", "-v", str(TEST_FILE)]
    if importlib.util.find_spec("pytest") is not None and importlib.util.find_spec("requests") is not None:
        return [sys.executable, "-m", "pytest", *pytest_args]

    uv_path = shutil.which("uv")
    if uv_path is not None:
        return [
            uv_path,
            "run",
            "--with",
            "pytest",
            "--with",
            "requests",
            "pytest",
            *pytest_args,
        ]

    raise RuntimeError("Neither pytest+requests nor uv is available to run tests.")


def main() -> int:
    """Run only the R25-T052 boundary tests and propagate pytest exit status."""
    cmd = build_pytest_command()
    print(f"Running command: {' '.join(cmd)}")

    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")

    collected_match = re.search(r"collected\s+(\d+)\s+items?", result.stdout)
    summary_match = re.search(r"=+\s+(.+?)\s+in\s+[\d.]+s\s+=+", result.stdout)

    test_count = collected_match.group(1) if collected_match else "unknown"
    summary = summary_match.group(1) if summary_match else f"exit code {result.returncode}"
    print(f"Reported test count: {test_count} | Result: {summary}")

    if test_count == "unknown" or int(test_count) == 0:
        return 1

    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
