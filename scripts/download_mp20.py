#!/usr/bin/env python3
"""Download the original CDVAE MP-20 splits at a recorded Git revision."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


def fetch(url, destination):
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(4):
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as source,
                temporary.open("wb") as out,
            ):
                while chunk := source.read(1024 * 1024):
                    out.write(chunk)
            os.replace(temporary, destination)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if len(args.revision) == 40 and all(c in "0123456789abcdef" for c in args.revision):
        revision = args.revision
    else:
        output = subprocess.check_output(
            [
                "git",
                "ls-remote",
                "https://github.com/txie-93/cdvae.git",
                f"refs/heads/{args.revision}",
            ],
            text=True,
            timeout=120,
        )
        if not output.strip():
            raise ValueError(f"Cannot resolve revision {args.revision}")
        revision = output.split()[0]
    manifest = {
        "repository": "https://github.com/txie-93/cdvae",
        "revision": revision,
        "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {},
    }
    for name in ("README.md", "train.csv", "val.csv", "test.csv"):
        destination = args.output / name
        url = f"https://raw.githubusercontent.com/txie-93/cdvae/{revision}/data/mp_20/{name}"
        print(f"Downloading {name} at {revision}", flush=True)
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite {destination}; choose a new output directory"
            )
        fetch(url, destination)
        info = {
            "url": url,
            "bytes": destination.stat().st_size,
            "sha256": (
                hashlib.file_digest(destination.open("rb"), "sha256").hexdigest()
                if hasattr(hashlib, "file_digest")
                else hashlib.sha256(destination.read_bytes()).hexdigest()
            ),
        }
        if name.endswith(".csv"):
            with destination.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if "cif" not in reader.fieldnames:
                    raise ValueError(f"Missing CIF column in {destination}")
                info["columns"] = reader.fieldnames
                info["structures"] = sum(1 for _ in reader)
        manifest["files"][name] = info
        (args.output / "download_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        print(json.dumps({"file": name, **info}), flush=True)


if __name__ == "__main__":
    main()
