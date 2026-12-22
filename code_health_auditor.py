"""
Code Health Auditor
-------------------
A lightweight static analysis tool using Python's built-in AST module
to inspect Python projects for line metrics, overly long functions,
and pending TODO/FIXME comments.

Author: Ahmed Hossam (https://github.com)
"""

import ast
import os
import re
from pathlib import Path


def analyze_file(file_path: Path) -> dict:
    """Analyze a single Python file for metrics, long functions, and TODOs."""
    stats = {
        "total_lines": 0,
        "code_lines": 0,
        "comment_lines": 0,
        "blank_lines": 0,
        "long_functions": [],
        "todos": [],
    }

    try:
        content = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, PermissionError):
        return stats

    lines = content.splitlines()
    stats["total_lines"] = len(lines)

    todo_pattern = re.compile(r"#\s*(TODO|FIXME|HACK|BUG)\b[:\s]*(.*)", re.IGNORECASE)

    for line_num, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            stats["blank_lines"] += 1
        elif stripped.startswith("#"):
            stats["comment_lines"] += 1
            match = todo_pattern.search(stripped)
            if match:
                stats["todos"].append((line_num, match.group(1).upper(), match.group(2)))
        else:
            stats["code_lines"] += 1
            if "#" in stripped:
                match = todo_pattern.search(stripped)
                if match:
                    stats["todos"].append((line_num, match.group(1).upper(), match.group(2)))

    # Use AST (Abstract Syntax Tree) to inspect function lengths
    try:
        tree = ast.parse(content)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_lineno = getattr(node, "end_lineno", node.lineno)
                length = end_lineno - node.lineno + 1
                if length > 30:
                    stats["long_functions"].append((node.name, length, node.lineno))
    except SyntaxError:
        pass

    return stats


def audit_directory(target_dir: str) -> None:
    """Scan a directory recursively and print a clean health report."""
    root = Path(target_dir)
    if not root.exists() or not root.is_dir():
        print(f"Error: '{target_dir}' is not a valid directory.")
        return

    py_files = [
        p for p in root.rglob("*.py")
        if "venv" not in p.parts and ".git" not in p.parts and "__pycache__" not in p.parts
    ]

    if not py_files:
        print("No Python (.py) files found in the specified directory.")
        return

    summary = {"files": len(py_files), "total": 0, "code": 0, "comments": 0, "blank": 0}
    all_long_funcs = []
    all_todos = []

    for py_file in py_files:
        rel_path = py_file.relative_to(root)
        file_stats = analyze_file(py_file)
        summary["total"] += file_stats["total_lines"]
        summary["code"] += file_stats["code_lines"]
        summary["comments"] += file_stats["comment_lines"]
        summary["blank"] += file_stats["blank_lines"]

        for func_name, length, lineno in file_stats["long_functions"]:
            all_long_funcs.append((str(rel_path), func_name, length, lineno))

        for lineno, tag, msg in file_stats["todos"]:
            all_todos.append((str(rel_path), lineno, tag, msg))

    print("\n" + "=" * 50)
    print(f"PYTHON PROJECT HEALTH REPORT: {root.resolve().name}")
    print("=" * 50)
    print(f"Files Scanned   : {summary['files']}")
    print(f"Total Lines     : {summary['total']}")
    print(f"Code Lines      : {summary['code']}")
    print(f"Comment Lines   : {summary['comments']}")
    print(f"Blank Lines     : {summary['blank']}")

    print("\n[!] Functions Over 30 Lines (Consider Refactoring):")
    if all_long_funcs:
        for file_name, func, length, line in all_long_funcs:
            print(f"  - {file_name}:{line} -> `{func}()` ({length} lines)")
    else:
        print("  None! All functions are concise.")

    print("\n[*] Pending Tasks (TODO / FIXME):")
    if all_todos:
        for file_name, line, tag, msg in all_todos:
            print(f"  - {file_name}:{line} [{tag}] {msg}")
    else:
        print("  None! No pending tags found.")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    folder = input("Enter project directory path (press Enter for current folder): ").strip()
    audit_directory(folder or ".")
