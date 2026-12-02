#!/usr/bin/env python3
"""Download and verify standard evaluation benchmarks for Loop-2D.

Produces inside `--out-dir`:
  - `aime24.jsonl`       (30 problems, HuggingFaceH4/aime_2024)
  - `aime25.jsonl`       (30 problems, MathArena/aime_2025)
  - `aime26.jsonl`       (30 problems, MathArena/aime_2026)
  - `amc23.jsonl`        (40 problems, math-ai/amc23)
  - `math500.jsonl`      (500 problems, HuggingFaceH4/MATH-500 or local cache)
  - `gpqa_diamond.jsonl` (198 PhD science problems, Idavidrein/gpqa or local cache)

Usage:
    python3 scripts/prepare_benchmarks.py --out-dir /path/to/benchmarks
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _parse_mc_gpqa_parquet(pq_path: Path) -> list[dict]:
    """Extract canonical Question + Correct/Incorrect Answers from 4-choice GPQA parquet."""
    import pyarrow.parquet as pq

    rows_out: list[dict] = []
    for idx, row in enumerate(pq.read_table(pq_path).to_pylist()):
        prob = str(row["problem"]).strip()
        sol = str(row["solution"]).strip()
        m_sol = re.search(r"([A-D])", sol)
        if not m_sol:
            raise ValueError(f"Cannot parse answer letter from GPQA row {idx}: {sol!r}")
        ans_letter = m_sol.group(1)

        # Split stem before `(A)` and extract options (A)..(D)
        m_opts = re.search(
            r"\n\s*\(A\)\s*(.*?)\n\s*\(B\)\s*(.*?)\n\s*\(C\)\s*(.*?)\n\s*\(D\)\s*(.*?)(?:\n\s*Please write|\Z)",
            prob,
            flags=re.DOTALL,
        )
        if not m_opts:
            raise ValueError(f"Cannot parse A-D options from GPQA row {idx}: {prob[:200]!r}")
        q_stem = prob[: m_opts.start()].strip()
        opt_map = {
            "A": m_opts.group(1).strip(),
            "B": m_opts.group(2).strip(),
            "C": m_opts.group(3).strip(),
            "D": m_opts.group(4).strip(),
        }
        correct = opt_map[ans_letter]
        incorrects = [opt_map[k] for k in ("A", "B", "C", "D") if k != ans_letter]
        rows_out.append(
            {
                "Question": q_stem,
                "Correct Answer": correct,
                "Incorrect Answer 1": incorrects[0],
                "Incorrect Answer 2": incorrects[1],
                "Incorrect Answer 3": incorrects[2],
                "Subdomain": str(row.get("domain", "")),
            }
        )
    if len(rows_out) != 198:
        raise RuntimeError(f"Expected 198 GPQA-Diamond items, got {len(rows_out)}")
    return rows_out


def prepare_all(out_dir: Path, local_math500: Path | None = None, local_gpqa_pq: Path | None = None) -> None:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. AIME 2024 (30)
    p_a24 = out_dir / "aime24.jsonl"
    if not p_a24.is_file():
        ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        rows = [{"id": f"aime24_{i}", "problem": str(r["problem"]).strip(), "answer": str(r["answer"]).strip()} for i, r in enumerate(ds)]
        assert len(rows) == 30, f"aime24 expected 30, got {len(rows)}"
        _write_jsonl(p_a24, rows)
        print(f"[prepare_benchmarks] wrote {p_a24} ({len(rows)} items)", flush=True)

    # 2. AIME 2025 (30)
    p_a25 = out_dir / "aime25.jsonl"
    if not p_a25.is_file():
        ds = load_dataset("MathArena/aime_2025", split="train")
        rows = [{"id": f"aime25_{i}", "problem": str(r["problem"]).strip(), "answer": str(r["answer"]).strip()} for i, r in enumerate(ds)]
        assert len(rows) == 30, f"aime25 expected 30, got {len(rows)}"
        _write_jsonl(p_a25, rows)
        print(f"[prepare_benchmarks] wrote {p_a25} ({len(rows)} items)", flush=True)

    # 3. AIME 2026 (30)
    p_a26 = out_dir / "aime26.jsonl"
    if not p_a26.is_file():
        ds = load_dataset("MathArena/aime_2026", split="train")
        rows = [{"id": f"aime26_{i}", "problem": str(r["problem"]).strip(), "answer": str(r["answer"]).strip()} for i, r in enumerate(ds)]
        assert len(rows) == 30, f"aime26 expected 30, got {len(rows)}"
        _write_jsonl(p_a26, rows)
        print(f"[prepare_benchmarks] wrote {p_a26} ({len(rows)} items)", flush=True)

    # 4. AMC 2023 (40)
    p_amc = out_dir / "amc23.jsonl"
    if not p_amc.is_file():
        ds = load_dataset("math-ai/amc23", split="test")
        rows = [
            {"id": f"amc23_{i}", "problem": str(r.get("problem") or r.get("question")).strip(), "answer": str(r["answer"]).strip()}
            for i, r in enumerate(ds)
        ]
        assert len(rows) == 40, f"amc23 expected 40, got {len(rows)}"
        _write_jsonl(p_amc, rows)
        print(f"[prepare_benchmarks] wrote {p_amc} ({len(rows)} items)", flush=True)

    # 5. MATH-500 (500)
    p_m500 = out_dir / "math500.jsonl"
    if not p_m500.is_file():
        if local_math500 is not None and local_math500.is_file():
            shutil.copy2(local_math500, p_m500)
            n_m = sum(1 for ln in p_m500.open() if ln.strip())
            assert n_m == 500, f"local math500 expected 500, got {n_m}"
            print(f"[prepare_benchmarks] copied {p_m500} ({n_m} items)", flush=True)
        else:
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            rows = [{"id": f"math500_{i}", "problem": str(r["problem"]).strip(), "answer": str(r["answer"]).strip()} for i, r in enumerate(ds)]
            assert len(rows) == 500, f"math500 expected 500, got {len(rows)}"
            _write_jsonl(p_m500, rows)
            print(f"[prepare_benchmarks] wrote {p_m500} ({len(rows)} items)", flush=True)

    # 6. GPQA-Diamond (198)
    p_gpqa = out_dir / "gpqa_diamond.jsonl"
    if not p_gpqa.is_file():
        if local_gpqa_pq is not None and local_gpqa_pq.is_file():
            rows = _parse_mc_gpqa_parquet(local_gpqa_pq)
        else:
            ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
            rows = [
                {
                    "Question": str(r["Question"]).strip(),
                    "Correct Answer": str(r["Correct Answer"]).strip(),
                    "Incorrect Answer 1": str(r["Incorrect Answer 1"]).strip(),
                    "Incorrect Answer 2": str(r["Incorrect Answer 2"]).strip(),
                    "Incorrect Answer 3": str(r["Incorrect Answer 3"]).strip(),
                }
                for r in ds
            ]
            assert len(rows) == 198, f"gpqa_diamond expected 198, got {len(rows)}"
        _write_jsonl(p_gpqa, rows)
        print(f"[prepare_benchmarks] wrote {p_gpqa} ({len(rows)} items)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare AIME 24/25/26, AMC 23, MATH-500, and GPQA-Diamond benchmarks")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-endpoint", type=str, default="")
    ap.add_argument("--local-math500", type=Path, default=None)
    ap.add_argument("--local-gpqa-parquet", type=Path, default=None)
    args = ap.parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    prepare_all(args.out_dir, local_math500=args.local_math500, local_gpqa_pq=args.local_gpqa_parquet)


if __name__ == "__main__":
    main()
