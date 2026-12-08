"""Resume a parallel download of a supported official TUM RGB-D archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from assets import sha256


SEQUENCES = {
    "freiburg3_long_office_household": (1_483_556_251, "c7cd8e1afb87c80e5744a356214819b110fa09b4744fa4ba0cc2382f9ba59e9c"),
    "freiburg2_desk": (1_893_351_095, "1a0756d72510a26e26e2a02bf0b6c69c2796619fca531e176fc2e5110173807c"),
    "freiburg1_room": (782_381_450, "5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da"),
}
PIECE_BYTES = 32 * 1024 * 1024


def download_piece(output, start, end, url, size):
    target = output / f"{start:010d}.part"
    pending = target.with_suffix(".pending")
    headers = target.with_suffix(".headers")
    expected = end - start + 1
    if target.exists() and target.stat().st_size == expected:
        return target
    expected_header = f"content-range: bytes {start}-{end}/{size}".encode()
    command = ["curl", "--fail", "--location", "--silent", "--show-error",
               "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "120",
               "--range", f"{start}-{end}", "--dump-header", str(headers), "--output", str(pending), url]
    for _ in range(5):
        process = subprocess.run(command)
        if (process.returncode == 0 and pending.stat().st_size == expected
                and expected_header in headers.read_bytes().lower().splitlines()):
            pending.replace(target)
            print(f"downloaded bytes {start:,}–{end:,}", flush=True)
            return target
    raise OSError(f"Cannot download bytes {start}–{end} from {url}")


def extract_archive(archive):
    name = archive.stem
    target = archive.parent / name
    if target.exists():
        if all((target / filename).is_file() for filename in ("rgb.txt", "depth.txt", "groundtruth.txt")):
            return target
        raise ValueError(f"Incomplete extraction already exists at {target}")
    with TemporaryDirectory(prefix=".extract-", dir=archive.parent) as staging:
        with tarfile.open(archive, mode="r|gz") as source:
            for member in source:
                path = PurePosixPath(member.name)
                if (not path.parts or path.parts[0] != name or ".." in path.parts
                        or "\\" in member.name or ":" in member.name or not (member.isfile() or member.isdir())):
                    raise ValueError(f"Unexpected TUM archive member: {member.name}")
                member.mode = 0o755 if member.isdir() else 0o644
                source.extract(member, path=staging, set_attrs=False)
        extracted = Path(staging) / name
        if not all((extracted / filename).is_file() for filename in ("rgb.txt", "depth.txt", "groundtruth.txt")):
            raise ValueError("Archive does not contain the expected RGB, depth, and pose indices")
        extracted.rename(target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=SEQUENCES, default="freiburg3_long_office_household")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--extract", action="store_true", help="Extract the verified archive beside the download")
    parser.add_argument("--verify-only", action="store_true", help="Check a local archive without downloading")
    options = parser.parse_args(argv)
    if options.workers <= 0:
        parser.error("--workers must be positive")
    options.output.mkdir(parents=True, exist_ok=True)
    name = f"rgbd_dataset_{options.sequence}.tgz"
    size, digest = SEQUENCES[options.sequence]
    url = f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/{options.sequence.split('_', 1)[0]}/{name}"
    archive = options.output / name
    if options.verify_only and not archive.is_file():
        parser.error(f"Missing local archive: {archive}")
    if not archive.exists():
        parts = options.output / (name + ".parts")
        parts.mkdir(exist_ok=True)
        starts = range(0, size, PIECE_BYTES)
        with ThreadPoolExecutor(max_workers=options.workers) as executor:
            tasks = [executor.submit(download_piece, parts, start, min(size, start + PIECE_BYTES) - 1, url, size)
                     for start in starts]
            paths = [task.result() for task in tasks]
        temp = archive.with_suffix(".tgz.assembling")
        with temp.open("wb") as combined:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, combined, length=1024 * 1024)
        if temp.stat().st_size != size:
            raise ValueError("TUM archive size did not match the server's declared size")
        if sha256(temp) != digest:
            raise ValueError("TUM archive did not match the pinned SHA-256")
        subprocess.run(["gzip", "-t", str(temp)], check=True)
        os.replace(temp, archive)
        for path in paths:
            path.unlink()
            path.with_suffix(".headers").unlink(missing_ok=True)
            path.with_suffix(".pending").unlink(missing_ok=True)
        parts.rmdir()
    else:
        if archive.stat().st_size != size:
            raise ValueError(f"Unexpected archive size: {archive.stat().st_size}")
        if sha256(archive) != digest:
            raise ValueError("TUM archive did not match the pinned SHA-256")
        subprocess.run(["gzip", "-t", str(archive)], check=True)
    record = {"file": name, "source": url, "bytes": size, "sha256": digest, "gzip_check": "passed"}
    manifest = archive.with_suffix(".json")
    pending = manifest.with_suffix(".json.pending")
    pending.write_text(json.dumps(record, indent=2) + "\n")
    pending.replace(manifest)
    print(json.dumps(record), flush=True)
    if options.extract:
        print(f"RGB-D frames available in {extract_archive(archive)}", flush=True)


if __name__ == "__main__":
    main()
