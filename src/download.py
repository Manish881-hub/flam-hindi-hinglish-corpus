#!/usr/bin/env python3
"""Download raw data for the Flam data-curation assignment.

Sources (all public, permissively licensed):
  1. ai4bharat/sangraha, verified Hindi split   -- CC-BY-4.0
  2. rvv-karma/English-Hinglish (train + test)  -- Apache-2.0
  3. festvox/cmu_hinglish_dog (train + test)    -- CC-BY-SA-3.0

Every source is recorded in raw/SOURCES.json with name, URL, license,
download date, and the sha256 of each downloaded file.
"""
import hashlib
import json
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "raw")
CHUNK = 1 << 20

HF = "https://huggingface.co/datasets"
QP = "resolve/refs%2Fconvert%2Fparquet/default"

SOURCES = [
    {
        "id": "sangraha-hin",
        "name": "AI4Bharat Sangraha, verified Hindi",
        "url": "https://huggingface.co/datasets/ai4bharat/sangraha",
        "files": [
            ("data-0.parquet",
             HF + "/ai4bharat/sangraha/resolve/main/verified/hin/data-0.parquet"),
        ],
        "license": "CC-BY-4.0",
        "lang": "hi",
    },
    {
        "id": "hinglish-rvv",
        "name": "rvv-karma/English-Hinglish (train+test)",
        "url": HF + "/rvv-karma/English-Hinglish",
        "files": [
            (name, HF + "/rvv-karma/English-Hinglish/" + QP + "/" + split + "/0000.parquet")
            for name, split in [("train.parquet", "train"), ("test.parquet", "test")]
        ],
        "license": "Apache-2.0",
        "lang": "hi-Latn",
    },
    {
        "id": "cmu-hinglish-dog",
        "name": "festvox/cmu_hinglish_dog (train+test)",
        "url": HF + "/festvox/cmu_hinglish_dog",
        "files": [
            (name, HF + "/festvox/cmu_hinglish_dog/" + QP + "/" + split + "/0000.parquet")
            for name, split in [("train.parquet", "train"), ("test.parquet", "test")]
        ],
        "license": "CC-BY-SA-3.0",
        "lang": "hi-Latn",
    },
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "flam-assignment/1.0"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    print("  %s  %.1f MB in %.0fs" % (dest, os.path.getsize(dest) / 1e6,
                                      time.time() - t0), flush=True)


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    records = []
    for src in SOURCES:
        print("[%s] %s (%s)" % (src["id"], src["name"], src["license"]), flush=True)
        files = []
        for name, url in src["files"]:
            dest = os.path.join(RAW_DIR, src["id"], name)
            if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
                fetch(url, dest)
            else:
                print("  exists, skipping: " + dest, flush=True)
            files.append({
                "path": os.path.relpath(dest, ROOT),
                "sha256": sha256(dest),
                "bytes": os.path.getsize(dest),
            })
        records.append({
            "id": src["id"],
            "name": src["name"],
            "url": src["url"],
            "license": src["license"],
            "lang": src["lang"],
            "download_date": time.strftime("%Y-%m-%d"),
            "files": files,
        })
    with open(os.path.join(RAW_DIR, "SOURCES.json"), "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()
