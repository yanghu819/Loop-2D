#!/usr/bin/env python3
"""Download, SHA256-verify, and reassemble Loop-2D checkpoints, cartridges, datasets, & benchmarks.

Fetches assets published under GitHub Release `v0.4.3-assets` on `yanghu819/Loop-2D`,
verifies every file and `< 950 MB` split `.tar.part_*` shard against `SHA256SUMS.txt`,
and streams multi-part tar archives directly into `tar -xf -` without requiring 2x disk space.

Examples:
    # List all available checkpoints, cartridges, datasets, and benchmarks on GitHub Release:
    python3 scripts/download_release_assets.py --list

    # Download & extract the 144 B P=3 Champion (18.7 GB Day-0 NVFP4) + all 828 benchmarks:
    python3 scripts/download_release_assets.py --models p3_144b_k6_nvfp4 --benchmarks --out-dir ./downloads

    # Download lightweight 96 B - 28.4 KB sidecar cartridges only (< 1 MB total):
    python3 scripts/download_release_assets.py --cartridges --out-dir ./cartridges

    # Download packed SFT training datasets (26M & 55M tokens) + all evaluation logs:
    python3 scripts/download_release_assets.py --datasets --evals --out-dir ./downloads
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

DEFAULT_REPO = "yanghu819/Loop-2D"
DEFAULT_TAG = "v0.4.3-assets"


def fetch_release_assets(repo: str, tag: str) -> dict[str, dict]:
    rel_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(rel_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "loop2d-downloader"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    rel_id = rel["id"]
    assets: dict[str, dict] = {}
    page = 1
    while True:
        u = f"https://api.github.com/repos/{repo}/releases/{rel_id}/assets?per_page=100&page={page}"
        r = urllib.request.Request(u, headers={"Accept": "application/vnd.github+json", "User-Agent": "loop2d-downloader"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            batch = json.loads(resp.read().decode("utf-8"))
        if not batch:
            break
        for a in batch:
            if a.get("state") == "uploaded":
                assets[a["name"]] = a
        if len(batch) < 100:
            break
        page += 1
    return assets


def fetch_sha256_map(assets: dict[str, dict]) -> dict[str, str]:
    if "SHA256SUMS.txt" not in assets:
        return {}
    url = assets["SHA256SUMS.txt"]["browser_download_url"]
    req = urllib.request.Request(url, headers={"User-Agent": "loop2d-downloader"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        txt = resp.read().decode("utf-8", errors="replace")
    out: dict[str, str] = {}
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_one(name: str, url: str, expected_size: int, expected_sha: str | None, dst_dir: Path) -> Path:
    dst = dst_dir / name
    if dst.is_file() and dst.stat().st_size == expected_size:
        if not expected_sha or sha256_file(dst) == expected_sha:
            print(f"[download] Verified cached {name} ({expected_size / 1e6:.1f} MB)", flush=True)
            return dst

    tmp = dst_dir / f"{name}.part"
    for attempt in range(1, 5):
        print(f"[download] Downloading {name} ({expected_size / 1e6:.1f} MB) [attempt {attempt}/4]...", flush=True)
        rc = subprocess.call(
            ["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-C", "-", "-o", str(tmp), url]
        )
        if rc == 0 and tmp.is_file() and tmp.stat().st_size == expected_size:
            if expected_sha:
                got = sha256_file(tmp)
                if got != expected_sha:
                    print(f"[download] SHA256 mismatch on {name}: got {got}, expected {expected_sha}", flush=True)
                    tmp.unlink(missing_ok=True)
                    continue
            tmp.replace(dst)
            print(f"[download] OK {name}", flush=True)
            return dst
    raise RuntimeError(f"Failed to download {name} from {url}")


def group_multipart_models(assets: dict[str, dict]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    pat = re.compile(r"^(.+)\.tar\.part_([a-z]{2})$")
    for name in sorted(assets):
        m = pat.match(name)
        if m:
            groups.setdefault(m.group(1), []).append(name)
    return groups


def stream_extract_parts(part_paths: list[Path], out_dir: Path) -> None:
    print(f"[extract] Streaming {len(part_paths)} shards into tar extraction under {out_dir}...", flush=True)
    proc = subprocess.Popen(["tar", "-xf", "-", "-C", str(out_dir)], stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for p in part_paths:
            with p.open("rb") as f:
                while True:
                    chunk = f.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    proc.stdin.write(chunk)
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"tar extraction failed with exit code {rc}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download, verify, and reassemble Loop-2D GitHub Release assets")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--out-dir", type=Path, default=Path("./downloads"))
    ap.add_argument("--list", action="store_true", help="List all live assets on GitHub Release and exit")
    ap.add_argument("--models", nargs="*", default=None, help="Model prefixes to download (e.g. p3_144b_k6_nvfp4 or 'all')")
    ap.add_argument("--cartridges", action="store_true", help="Download all standalone attnres_2d_extra.pt cartridges")
    ap.add_argument("--benchmarks", action="store_true", help="Download & extract benchmarks-loop2d-v1.tar.gz")
    ap.add_argument("--datasets", action="store_true", help="Download packed-math-sft-26m & 55m tarballs")
    ap.add_argument("--evals", action="store_true", help="Download all 32k evaluation & training log tarballs")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel shard downloads")
    ap.add_argument("--keep-parts", action="store_true", help="Keep .tar.part_* files after extracting")
    args = ap.parse_args()

    assets = fetch_release_assets(args.repo, args.tag)
    sha_map = fetch_sha256_map(assets)
    model_groups = group_multipart_models(assets)
    cartridges = sorted(k for k in assets if k.endswith("_extra.pt"))
    datasets = sorted(k for k in assets if k.startswith("packed-") and ".tar" in k)
    benchmarks = sorted(k for k in assets if k.startswith("benchmarks-"))
    evals = sorted(k for k in assets if k.endswith("_logs.tar.gz") or k.startswith("eval_") or k.startswith("summary_"))

    if args.list or (
        args.models is None and not (args.cartridges or args.benchmarks or args.datasets or args.evals)
    ):
        total_gb = sum(a["size"] for a in assets.values()) / 1e9
        print(f"=== Loop-2D Release `{args.repo}@{args.tag}` ({len(assets)} uploaded assets, {total_gb:.1f} GB) ===")
        print("\n[1] Full 26.4B Day-0 NVFP4 Checkpoints (--models <name> | all):")
        for m, parts in sorted(model_groups.items()):
            sz_gb = sum(assets[p]["size"] for p in parts) / 1e9
            print(f"  - {m:32s} ({len(parts):2d} shards, {sz_gb:.2f} GB)")
        print(f"\n[2] Standalone Minimalist & Full Cartridges (--cartridges, {len(cartridges)} files):")
        for c in cartridges:
            print(f"  - {c:44s} ({assets[c]['size']:,} B)")
        print(f"\n[3] Decontaminated Packed SFT Datasets (--datasets, {len(datasets)} files):")
        for d in datasets:
            print(f"  - {d:44s} ({assets[d]['size'] / 1e6:.1f} MB)")
        print(f"\n[4] Evaluation Benchmarks (--benchmarks, {len(benchmarks)} files):")
        for b in benchmarks:
            print(f"  - {b:44s} ({assets[b]['size'] / 1e6:.2f} MB)")
        print(f"\n[5] Training & 32k Evaluation Logs (--evals, {len(evals)} files):")
        for e in evals:
            print(f"  - {e:44s} ({assets[e]['size'] / 1e3:.1f} KB)")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    single_targets: list[str] = []
    if args.cartridges:
        single_targets.extend(cartridges)
    if args.benchmarks:
        single_targets.extend(benchmarks)
    if args.datasets:
        single_targets.extend(datasets)
    if args.evals:
        single_targets.extend(evals)

    selected_models: list[str] = []
    if args.models:
        if "all" in args.models:
            selected_models = sorted(model_groups)
        else:
            for req_m in args.models:
                key = req_m if req_m in model_groups else f"{req_m}_nvfp4"
                if key not in model_groups:
                    raise KeyError(f"Unknown model '{req_m}'. Available: {sorted(model_groups)}")
                selected_models.append(key)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {
            pool.submit(
                download_one,
                name,
                assets[name]["browser_download_url"],
                int(assets[name]["size"]),
                sha_map.get(name),
                args.out_dir,
            ): name
            for name in single_targets
        }
        for fut in as_completed(futs):
            p = fut.result()
            if p.name.endswith(".tar.gz") and args.benchmarks and p.name.startswith("benchmarks-"):
                subprocess.run(["tar", "-xzf", str(p), "-C", str(args.out_dir)], check=True)

    for m in selected_models:
        parts = model_groups[m]
        part_dir = args.out_dir / "_shards"
        part_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            fut_map = {
                pool.submit(
                    download_one,
                    pn,
                    assets[pn]["browser_download_url"],
                    int(assets[pn]["size"]),
                    sha_map.get(pn),
                    part_dir,
                ): pn
                for pn in parts
            }
            downloaded = {fut_map[f]: f.result() for f in as_completed(fut_map)}
        ordered = [downloaded[pn] for pn in parts]
        stream_extract_parts(ordered, args.out_dir)
        if not args.keep_parts:
            for p in ordered:
                p.unlink(missing_ok=True)
        print(f"[done] Extracted {m} under {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
