"""Check that every notebook has an up-to-date HTML export.

marimo stores the MD5 of the notebook source in the export, in a
`<marimo-code-hash>` tag. If it doesn't match the current `.py` file, the
notebook was changed after it was exported.

Usage: python scripts/check_notebook_exports.py
"""

import hashlib
import os
import re
import sys
from pathlib import Path

NOTEBOOKS_DIR = Path("notebooks")
EXPORTS_DIR = Path("site/notebooks")
CODE_HASH_TAG = re.compile(r"<marimo-code-hash[^>]*>\s*(\w+)\s*</marimo-code-hash>")


def error(file: Path, message: str) -> None:
    # On GitHub Actions, show the error as an annotation on the file
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::error file={file}::{message}")
    else:
        print(f"{file}: {message}")


def check_notebook(notebook: Path) -> bool:
    export = EXPORTS_DIR / f"{notebook.stem}.html"
    export_command = f"uv run marimo export html {notebook} -o {export}"

    if not export.exists():
        error(notebook, f"no HTML export found. Run: {export_command}")
        return False

    match = CODE_HASH_TAG.search(export.read_text(encoding="utf-8"))
    if match is None:
        error(
            export,
            "no <marimo-code-hash> tag found. The marimo export format may "
            "have changed, update this script.",
        )
        return False

    if match.group(1) != hashlib.md5(notebook.read_bytes()).hexdigest():
        error(notebook, f"changed since its last export. Run: {export_command}")
        return False

    return True


def main() -> int:
    notebooks = sorted(NOTEBOOKS_DIR.glob("*.py"))
    results = [check_notebook(notebook) for notebook in notebooks]

    if not all(results):
        print(f"{results.count(False)} of {len(notebooks)} notebook exports are missing or outdated.")
        return 1

    print(f"All {len(notebooks)} notebook exports are up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
