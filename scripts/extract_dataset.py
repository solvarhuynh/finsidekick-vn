"""Extract the official KolektorSDD2 archive into ``data/raw/KolektorSDD2``.

The archive is treated as untrusted input: every member path is resolved and
checked against the destination (zip-slip guard), and an existing non-empty
destination is refused unless ``--force`` is given. Extraction is a separate
step from the audit so the audit can be re-run without touching raw data.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", default="data/KolektorSDD2.zip", help="path to the official archive")
    parser.add_argument("--dest", default="data/raw/KolektorSDD2", help="extraction directory")
    parser.add_argument("--force", action="store_true", help="extract into a non-empty destination")
    parser.add_argument("--no-verify", action="store_true", help="skip CRC verification of the archive")
    return parser.parse_args(argv)


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    archive = resolve(args.zip)
    dest = resolve(args.dest).resolve()

    if not archive.is_file():
        print(f"ERROR: archive not found: {archive}", file=sys.stderr)
        print(
            "Download KolektorSDD2 from https://www.vicos.si/Downloads/KolektorSDD2/ "
            "(license CC BY-NC-SA 4.0) and place it at data/KolektorSDD2.zip.",
            file=sys.stderr,
        )
        return 2

    with zipfile.ZipFile(archive) as handle:
        if not args.no_verify:
            first_bad = handle.testzip()
            if first_bad is not None:
                print(f"ERROR: archive is corrupt at entry {first_bad!r}", file=sys.stderr)
                return 3

        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()) and not args.force:
            print(f"ERROR: destination is not empty: {dest} (pass --force to extract anyway)", file=sys.stderr)
            return 4

        files = 0
        for info in handle.infolist():
            target = (dest / info.filename).resolve()
            if not target.is_relative_to(dest):
                print(f"ERROR: unsafe member path in archive: {info.filename!r}", file=sys.stderr)
                return 5
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(info) as source, open(target, "wb") as sink:
                sink.write(source.read())
            files += 1

    print(f"extracted {files} files -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
