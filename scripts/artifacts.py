"""Verify and install the MNIST experiment assets. Download only with --download."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parents[1]
TAG = "experiment-evidence-v1"
BASE = "https://github.com/hu907958184-source/MURE-Repro-Improvement/releases/download/" + TAG
MAX_MEMBER = 41_000_000


def digest(stream):
    result = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def matches(path, record):
    if not path.is_file() or path.stat().st_size != int(record["bytes"]):
        return False
    with path.open("rb") as stream:
        return digest(stream) == record["sha256"]


def fetch(path, record):
    if path.exists():
        if not matches(path, record):
            raise ValueError(f"Unexpected existing file {path}. Choose a clean directory.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        url = f"{BASE}/{path.name}"
        print(f"Downloading {path.name} ({record['bytes']} bytes)", flush=True)
        with urlopen(url, timeout=120) as response, partial.open("wb") as out:
            limit = int(record["bytes"])
            for block in iter(lambda: response.read(1024 * 1024), b""):
                if out.tell() + len(block) > limit:
                    raise ValueError("Unexpected response length")
                out.write(block)
        if not matches(partial, record):
            raise ValueError(f"Downloaded bytes differ from configs/release.csv for {path.name}")
        with partial.open("rb") as src, path.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    finally:
        partial.unlink(missing_ok=True)


def inspect(archive, root, prefix):
    items = archive.infolist()
    names = {item.filename for item in items}
    if len(names) != len(items) or not {"MANIFEST.csv", "README.txt"} <= names:
        raise ValueError("Invalid archive directory")
    for item in items:
        if stat.S_ISLNK(item.external_attr >> 16) or item.is_dir() or item.file_size > MAX_MEMBER:
            raise ValueError(f"Unsafe archive member {item.filename}")
    entries = list(csv.DictReader(io.StringIO(archive.read("MANIFEST.csv").decode("utf-8-sig"))))
    if len(entries) != len(names) - 2 or {e["path"] for e in entries} != names - {"MANIFEST.csv", "README.txt"}:
        raise ValueError("File list does not match MANIFEST.csv")
    for entry in entries:
        member = entry["path"]
        rel = PurePosixPath(member)
        if (not re.fullmatch(r"[a-zA-Z0-9./_-]+", member) or ".." in rel.parts
                or rel.as_posix() != member or rel.parts[0] != prefix):
            raise ValueError(f"Unsafe path {member}")
        path = root.joinpath(*rel.parts)
        if root not in path.resolve().parents or path.is_symlink():
            raise ValueError(f"Unexpected destination {member}")
        if path.exists() and not matches(path, entry):
            raise ValueError(f"Refusing to replace changed file {member}")
        with archive.open(member) as stream:
            if archive.getinfo(member).file_size != int(entry["bytes"]) or digest(stream) != entry["sha256"]:
                raise ValueError(f"Payload mismatch {member}")
    return entries


def select(which, name):
    if which == "predictions":
        return name == "mure-predictions.zip"
    if name == "mure-predictions.zip":
        return False
    if which == "03":
        return name == "mure-fcnn-01pct.zip"
    if which == "02":
        return name.endswith("-01pct.zip")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("predictions", "inputs", "01", "02", "03", "04"),
                        help="inputs selects all models and mutants. Batch numbers select required inputs.")
    parser.add_argument("--assets", type=Path, default=ROOT / "release-assets", help="directory of release ZIPs")
    parser.add_argument("--root", type=Path, default=ROOT, help="parent for local-inputs/ and evidence/")
    parser.add_argument("--download", action="store_true", help="fetch absent files from the pinned GitHub release")
    parser.add_argument("--check-only", action="store_true", help="verify archives without installing their contents")
    args = parser.parse_args()
    with (ROOT / "configs/release.csv").open(encoding="utf-8-sig", newline="") as f:
        records = [r for r in csv.DictReader(f) if select(args.group, r["file"])]
    expected = {"predictions": 1, "02": 2, "03": 1}.get(args.group, 6)
    if len(records) != expected or len({r["file"] for r in records}) != expected:
        raise ValueError("Unexpected release configuration")
    prefix = "evidence" if args.group == "predictions" else "local-inputs"
    root = args.root.resolve()
    for record in records:
        if not re.fullmatch(r"mure-(?:predictions|(?:fcnn|lenet5)-0[135]pct)\.zip", record["file"]):
            raise ValueError("Unexpected filename in release configuration")
        path = args.assets / record["file"]
        if args.download:
            fetch(path, record)
        if not matches(path, record):
            raise ValueError(f"Missing or changed archive {path}. See docs/artifacts.md.")
        with ZipFile(path) as archive:
            entries = inspect(archive, root, prefix)
            if not args.check_only:
                for entry in entries:
                    target = root / entry["path"]
                    if target.exists():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry["path"]) as src, target.open("xb") as dest:
                        shutil.copyfileobj(src, dest)
                    if not matches(target, entry):
                        raise ValueError(f"Copy mismatch for {entry['path']}")
            print(f"Verified {path.name} ({len(entries)} payload files)")
    print("Checks passed." if args.check_only else f"Checked and installed in {root / prefix}")


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        if exc.code == 404:
            sys.exit(f"Release {TAG} or a requested asset is unavailable. "
                     "See docs/artifacts.md for manual installation.")
        sys.exit(f"GitHub download failed with HTTP {exc.code}.")
    except (OSError, KeyError, BadZipFile, ValueError) as exc:
        sys.exit(f"Artifact check failed: {exc}")
