"""Extract a balanced parent-labeled EnesBabyCries subset without full download.

The public OSF audio archive is large. This script reads ZIP byte ranges and
extracts up to N clips per directly mappable class: hunger -> hungry,
discomfort -> discomfort, loneliness -> lonely. It balances selected records
round-robin across the dataset's baby IDs and writes a merge manifest.

The data.zip metadata archive must already be present at data/enesbabycries/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath

import pandas as pd


ARCHIVE_URL = "https://osf.io/download/425vd/"
LABEL_MAP = {"hunger": "hungry", "discomfort": "discomfort", "loneliness": "lonely"}


class RangeZipReader(io.RawIOBase):
    """Seekable read-only file interface backed by cached HTTP byte ranges."""

    def __init__(self, url: str, block_size: int = 4194304, cache_blocks: int = 4):
        self.url = url
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.position = 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith("bytes 0-0/"):
                raise RuntimeError(f"OSF did not honor byte-range request: {content_range}")
            self.length = int(content_range.rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.position + offset
        elif whence == io.SEEK_END:
            target = self.length + offset
        else:
            raise ValueError("invalid whence")
        if target < 0:
            raise ValueError("negative seek position")
        self.position = min(target, self.length)
        return self.position

    def _block(self, block_number: int) -> bytes:
        if block_number in self.cache:
            self.cache.move_to_end(block_number)
            return self.cache[block_number]
        start = block_number * self.block_size
        end = min(self.length - 1, start + self.block_size - 1)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
        if len(data) != end - start + 1:
            raise IOError(f"Short range response at {start}: got {len(data)} bytes")
        self.cache[block_number] = data
        if len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        if self.position >= self.length:
            return b""
        if size is None or size < 0:
            size = self.length - self.position
        size = min(size, self.length - self.position)
        output = bytearray()
        while size:
            block_number = self.position // self.block_size
            block = self._block(block_number)
            offset = self.position % self.block_size
            take = min(size, len(block) - offset)
            output.extend(block[offset:offset + take])
            self.position += take
            size -= take
        return bytes(output)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def round_robin_sample(frame: pd.DataFrame, per_class: int) -> pd.DataFrame:
    """Select evenly across babies so one prolific child does not dominate."""
    rng = __import__("numpy").random.default_rng(42)
    queues = []
    for _, group in frame.groupby("baby", sort=True):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        queues.append(list(indices))
    order = list(range(len(queues)))
    rng.shuffle(order)
    selected = []
    while len(selected) < per_class:
        advanced = False
        for i in order:
            if queues[i] and len(selected) < per_class:
                selected.append(queues[i].pop())
                advanced = True
        if not advanced:
            break
    return frame.loc[selected].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--per-class", type=int, default=1000)
    args = parser.parse_args()
    enes_root = args.project_dir / "data" / "enesbabycries"
    metadata_zip = enes_root / "data.zip"
    if not metadata_zip.exists():
        raise FileNotFoundError(metadata_zip)

    with zipfile.ZipFile(metadata_zip) as metadata:
        frame = pd.read_csv(metadata.open("dataset_44605_full.csv"))
    frame = frame[frame["cause_parents_engl"].isin(LABEL_MAP)].copy()
    frame["target"] = frame["cause_parents_engl"].map(LABEL_MAP)

    audio_archive = enes_root / "audio_EnesBabyCries1B_cries.zip"
    if audio_archive.exists():
        audio_context = zipfile.ZipFile(audio_archive)
        remote = None
        print("Reading downloaded EnesBabyCries archive…", flush=True)
    else:
        print("Reading remote archive index with HTTP byte ranges…", flush=True)
        remote = RangeZipReader(ARCHIVE_URL)
        audio_context = zipfile.ZipFile(remote)
    with audio_context as audio_zip:
        # The central directory is at the archive tail, so fetch it in large
        # blocks. Then use small blocks for the selected audio entries.
        if remote is not None:
            remote.block_size = 1048576
            remote.cache_blocks = 96
            remote.cache.clear()
        members = {}
        for info in audio_zip.infolist():
            if not info.is_dir():
                members.setdefault(PurePosixPath(info.filename).name.lower(), []).append(info)

        selected = []
        for target in sorted(LABEL_MAP.values()):
            candidates = frame[frame["target"] == target]
            candidates = candidates[candidates["file"].map(lambda name: name.lower() in members)]
            chosen = round_robin_sample(candidates, args.per_class)
            selected.append(chosen)
            print(f"{target}: {len(chosen)} selected from {chosen['baby'].nunique()} babies", flush=True)
        chosen = pd.concat(selected, ignore_index=True)
        chosen["_offset"] = chosen["file"].map(
            lambda name: members[name.lower()][0].header_offset
        )
        chosen = chosen.sort_values("_offset").drop(columns="_offset")

        sample_root = enes_root / "merged_samples"
        existing_hashes = set()
        local_root = args.project_dir / "Baby Cry Sence Dataset"
        for path in local_root.rglob("*.wav"):
            existing_hashes.add(file_sha256(path))

        manifest = []
        seen_hashes = set(existing_hashes)
        for i, row in enumerate(chosen.itertuples(index=False), start=1):
            info = members[row.file.lower()][0]
            target = row.target
            baby = str(row.baby)
            out_dir = sample_root / target / baby
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / PurePosixPath(info.filename).name
            payload = audio_zip.read(info)
            digest = hashlib.sha256(payload).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            out_path.write_bytes(payload)
            manifest.append({
                "file": row.file, "baby": baby,
                "cause_parents_engl": row.cause_parents_engl,
                "mapped_class": target, "path": str(out_path),
            })
            if i % 100 == 0:
                print(f"Extracted {i}/{len(chosen)} checked; {len(manifest)} unique clips", flush=True)

    manifest_path = enes_root / "merged_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]) if manifest else ["file"])
        writer.writeheader()
        writer.writerows(manifest)
    summary = {
        "source": "EnesBabyCries1B, public OSF project https://osf.io/ru7na/",
        "source_label": "cause stated by parent",
        "mapping": LABEL_MAP,
        "per_class_requested": args.per_class,
        "unique_clips_added": len(manifest),
        "classes_added": dict(__import__("collections").Counter(row["mapped_class"] for row in manifest)),
        "manifest": str(manifest_path),
        "note": "pain, other, and unknown labels were excluded; no label was invented for them",
    }
    (enes_root / "merged_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
