"""Resumable parallel download of EnesBabyCries1B from its public OSF archive."""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path


URL = "https://osf.io/download/425vd/"
TOTAL = 1_731_235_114


def fetch_chunk(index: int, start: int, end: int, folder: Path) -> Path:
    path = folder / f"chunk-{index:02d}.part"
    expected = end - start + 1
    while path.exists() and path.stat().st_size > expected:
        path.unlink()
    while not path.exists() or path.stat().st_size < expected:
        offset = path.stat().st_size if path.exists() else 0
        request_start = start + offset
        request = urllib.request.Request(
            URL, headers={"Range": f"bytes={request_start}-{end}"}
        )
        last_error = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    content_range = response.headers.get("Content-Range", "")
                    expected_prefix = f"bytes {request_start}-{end}/"
                    if not content_range.startswith(expected_prefix):
                        raise IOError(f"Unexpected range response: {content_range}")
                    mode = "ab" if offset else "wb"
                    with path.open(mode) as target:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            target.write(block)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                time.sleep(2 ** attempt)
        if last_error is not None:
            raise last_error
    if path.stat().st_size != expected:
        raise IOError(f"Bad chunk size for {path.name}: {path.stat().st_size} != {expected}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.project_dir / "data" / "enesbabycries"
    parts = root / "download_parts"
    parts.mkdir(parents=True, exist_ok=True)
    output = root / "audio_EnesBabyCries1B_cries.zip"
    if output.exists() and output.stat().st_size == TOTAL:
        print(f"Already downloaded: {output}")
        return

    chunk_size = (TOTAL + args.workers - 1) // args.workers
    jobs = []
    for i in range(args.workers):
        start = i * chunk_size
        if start >= TOTAL:
            break
        end = min(TOTAL - 1, start + chunk_size - 1)
        jobs.append((i, start, end))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_chunk, i, start, end, parts) for i, start, end in jobs]
        while not all(f.done() for f in futures):
            done = sum(1 for f in futures if f.done())
            downloaded = sum(p.stat().st_size for p in parts.glob("chunk-*.part"))
            print(f"Downloaded {downloaded:,}/{TOTAL:,} bytes; {done}/{len(futures)} chunks complete", flush=True)
            time.sleep(10)
        for future in futures:
            future.result()

    temp_output = output.with_suffix(".assembling")
    with temp_output.open("wb") as target:
        for i, _, _ in jobs:
            with (parts / f"chunk-{i:02d}.part").open("rb") as source:
                while block := source.read(4 * 1024 * 1024):
                    target.write(block)
    if temp_output.stat().st_size != TOTAL:
        raise IOError(f"Assembled archive has {temp_output.stat().st_size} bytes; expected {TOTAL}")
    os.replace(temp_output, output)
    print(f"Saved {output} ({TOTAL:,} bytes)")


if __name__ == "__main__":
    main()
