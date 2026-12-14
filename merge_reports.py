"""Merge the built reports in the order supplied by build_reports.sh."""

import argparse
from pathlib import Path

from pypdf import PdfWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("parts", type=Path, nargs="+")
    args = parser.parse_args()
    with PdfWriter() as writer:
        for part in args.parts:
            writer.append(part, outline_item=part.stem, import_outline=False)
        writer.add_metadata({
            "/Title": "Current Version - Basket Option Pricing",
            "/Subject": "LaTeX reports, Parts 0-6",
        })
        writer.write(args.output)


if __name__ == "__main__":
    main()
