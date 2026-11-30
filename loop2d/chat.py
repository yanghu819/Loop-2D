"""Interactive Streaming CLI for 26.4B `TML-d24-varloop` (`Inkling VarLoop`) + `2D-AttnRes`.

Features:
  - Instant zero-reload gear shifting across vertical loop depths (`P=1` 1.0x KV, `P=2` 1.5x KV,
    `P=3` 2.0x KV, `P=4` test-time depth extrapolation) via `/p <1..5>` or `--loop-passes`.
  - Live causal wire-cut A/B toggle (`/cut on` vs `/cut off`) on the exact same in-memory weights.
  - Real-time token streaming with live `tok/s`, active KV cache footprint, and `2D-AttnRes` carry telemetry.

Usage:
  # Interactive REPL
  python -m loop2d.chat --ckpt /path/to/ckpt --mode attnres_2d --loop-passes 2

  # Single-prompt streaming execution
  python -m loop2d.chat --ckpt /path/to/ckpt --loop-passes 2 --prompt "Find all primes p such that p^2 + 2 is prime."
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

from loop2d.looped_moe import AttnRes2DLoopedMoE, generate_stream_looped_moe


def run_one_turn(
    model: AttnRes2DLoopedMoE,
    tok: AutoTokenizer,
    prompt: str,
    eos_ids: set[int],
    loop_passes: int,
    carry_cut: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
    device: torch.device,
) -> None:
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    prompt_ids = tok.encode(rendered, add_special_tokens=False)

    carry_tag = "OFF (--carry-cut)" if carry_cut or not model.has_carry else f"ON ({model.mode})"
    kv_mult = 1.0 + 0.5 * (loop_passes - 1)
    print(f"\n[Inkling-2D | P={loop_passes} ({kv_mult:.1f}x KV) | 2D-Carry={carry_tag} | prompt={len(prompt_ids)} tok]", flush=True)
    print("-" * 78, flush=True)

    buf_ids: list[int] = []
    printed_len = 0
    last_stats: dict[str, float | int] = {}

    for tid, stats in generate_stream_looped_moe(
        model=model,
        prompt_ids=prompt_ids,
        eos_ids=eos_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        carry_cut=carry_cut,
        active_loop_passes=loop_passes,
        device=device,
    ):
        last_stats = stats
        buf_ids.append(tid)
        txt = tok.decode(buf_ids, skip_special_tokens=False)
        txt_clean = (
            txt.replace("<|message_model|>", "")
            .replace("<|content_thinking|>", "\n[Thinking]\n")
            .replace("<|content_thought|>", "\n[Thought]\n")
            .replace("<|content_text|>", "\n\n[Answer]\n")
            .replace("<|end_message|>", "")
            .replace("<|content_model_end_sampling|>", "")
        )
        if len(txt_clean) > printed_len:
            sys.stdout.write(txt_clean[printed_len:])
            sys.stdout.flush()
            printed_len = len(txt_clean)

    print("\n" + "-" * 78)
    if last_stats:
        print(
            f"[Telemetry] gen={last_stats['gen_tokens']} tok | "
            f"decode={last_stats['decode_tok_per_s']:.1f} tok/s (prefill {last_stats['prefill_s']:.2f}s) | "
            f"KV={last_stats['kv_cache_gib']:.3f} GiB (+0 B extra) | "
            f"|H_t|_rms={last_stats['carry_rms']:.3f}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Streaming CLI for Inkling VarLoop + 2D-AttnRes")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to BF16 checkpoint directory")
    p.add_argument("--extra", type=Path, default=None, help="Optional standalone 10KB attnres_2d_extra.pt cartridge")
    p.add_argument("--mode", choices=list(AttnRes2DLoopedMoE.VALID_MODES), default="attnres_2d")
    p.add_argument("--max-loop-passes", type=int, default=3, help="Max loop passes initialized in memory")
    p.add_argument("--loop-passes", type=int, default=2, help="Initial active vertical loop passes P (1..5)")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--reasoning-effort", default="high", choices=["low", "medium", "high"])
    p.add_argument("--carry-cut", action="store_true", help="Start with horizontal 2D carry severed (H_t <- 0)")
    p.add_argument("--prompt", type=str, default="", help="Run a single prompt and exit")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    tok = AutoTokenizer.from_pretrained(str(args.ckpt))
    eos_ids = {200006, 199999}
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))

    max_p = max(args.max_loop_passes, args.loop_passes)
    model = AttnRes2DLoopedMoE.from_bf16_dir(
        args.ckpt,
        mode=args.mode,
        loop_num_passes=max_p,
        extra_path=args.extra,
        grad_checkpoint=False,
        attn_backend="eager",
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device=device,
    ).eval()

    if args.prompt:
        run_one_turn(
            model, tok, args.prompt, eos_ids, args.loop_passes, args.carry_cut,
            args.max_new_tokens, args.temperature, args.top_p, args.reasoning_effort, device,
        )
        return

    cur_p = args.loop_passes
    cur_cut = args.carry_cut
    print(
        f"Loaded Inkling-2D ({args.mode}, +{model.count_added_params():,} scalars) on {device}.\n"
        "Commands: `/p <1..5>` switch VarLoop depth | `/cut on|off` toggle 2D carry | `/quit` exit.",
        flush=True,
    )
    while True:
        try:
            line = input(f"\n[P={cur_p} cut={'on' if cur_cut else 'off'}] >>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line.startswith("/p "):
            try:
                cur_p = max(1, min(5, int(line.split()[1])))
                print(f"Switched active VarLoop depth -> P={cur_p} (zero weight reload).", flush=True)
            except ValueError:
                print("Usage: /p <1..5>", flush=True)
            continue
        if line.startswith("/cut"):
            parts = line.split()
            cur_cut = (parts[1].lower() == "on") if len(parts) > 1 else (not cur_cut)
            print(f"2D-AttnRes carry-cut -> {'ON (H_t <- 0)' if cur_cut else 'OFF (2D carry active)'}", flush=True)
            continue

        run_one_turn(
            model, tok, line, eos_ids, cur_p, cur_cut,
            args.max_new_tokens, args.temperature, args.top_p, args.reasoning_effort, device,
        )


if __name__ == "__main__":
    main()
