#!/usr/bin/env python3
"""Export all data needed by the static React site.

Usage:
    python scripts/export_site_data.py
    python scripts/export_site_data.py --out web/public/data

The generated JSON is committed by the nightly GitHub Actions workflow and is
served unchanged by Cloudflare Pages.  No Streamlit server is involved.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.site_exports import export_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Export static JSON for the React site.")
    parser.add_argument(
        "--out",
        default=str(ROOT / "web" / "public" / "data"),
        help="Destination directory (default: web/public/data)",
    )
    args = parser.parse_args()

    started = time.time()
    summary = export_all(args.out)
    elapsed = time.time() - started
    print(
        f"[export] {summary['files']} JSON files, "
        f"{summary['bytes'] / (1024 * 1024):.1f} MB, "
        f"{summary['predictions']['historical']} historical / "
        f"{summary['predictions']['upcoming']} upcoming predictions "
        f"in {elapsed:.1f}s"
    )
    print(f"[export] output: {summary['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
