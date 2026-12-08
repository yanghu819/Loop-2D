#!/usr/bin/env python3
"""Stage-0A (8x B300 Parallel): Coupled (T x P) `DynGraphExec` 2D Phase Diagram & Real Python `PySilent-CoT`.

Launches 8 independent B300 GPU workers in parallel (`--worker-id 0..7` or `--launch-all`):
  - Worker 0 (GPU 0): `DynGraphExec` — `loop_2d` (Ours: beta in (0,2), Multi-Loop DeepSup, P_train=4)
                      + Same-Weight `Wire-Cut` + `P_test in {1,2,4,8,12}` x `T_test in {8,16,32,48,64}` + Wavefront!
  - Worker 1 (GPU 1): `DynGraphExec` — `1d_loop` (Iso-Param Pure-Attention Vertical Loop + Multi-Loop DeepSup)
  - Worker 2 (GPU 2): `DynGraphExec` — `1d_isoflop_deltanet` (26L Unshared 2:1 Gated-DeltaNet/Attn Hybrid, Iso-FLOP)
  - Worker 3 (GPU 3): `DynGraphExec` — `1d_isoflop_attn` (26L Unshared Pure-Attention Deep Transformer, Iso-FLOP)
  - Worker 4 (GPU 4): `DynGraphExec` — Ablations: `loop_2d_no_deepsup` (terminal loss only) & `loop_2d_beta1` (beta in (0,1))
  - Worker 5 (GPU 5): `PySilent-CoT` — `loop_2d` (100% -> 50% -> 25% -> 0% Silent Execution + Wavefront Wall-Clock!)
  - Worker 6 (GPU 6): `PySilent-CoT` — `1d_loop` (100% -> 50% -> 25% -> 0% Silent Execution + Wavefront Wall-Clock!)
  - Worker 7 (GPU 7): `PySilent-CoT` — `1d_isoflop_deltanet` (26L Unshared Hybrid, Iso-FLOP)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from loop2d.native_loop2d import NativeLoop2DConfig, NativeLoop2DForCausalLM
from loop2d.wavefront_2d import AntiDiagonal2DWavefrontEngine


S5_GENS = [
    (1, 0, 2, 3, 4),  # (0 1) transposition (det -1, requires negative eigenvalue!)
    (0, 2, 1, 3, 4),  # (1 2)
    (0, 1, 3, 2, 4),  # (2 3)
    (0, 1, 2, 4, 3),  # (3 4)
    (1, 2, 3, 4, 0),  # 5-cycle (0 1 2 3 4)
    (2, 0, 1, 4, 3),  # (0 2 1)(3 4)
]

DYN_PAD = 0
DYN_BOS = 1
DYN_SEP = 2
DYN_STEP = 3
DYN_ANS = 4
DYN_EOS = 5
DYN_EDGE = 6
DYN_NODE_BASE = 10  # 10..29 (20 nodes; 0..3 are sinks!)
DYN_GEN_BASE = 35   # 35..40 (6 S_5 generators)
DYN_VAL_BASE = 45   # 45..49 (register values 0..4)
DYN_VOCAB_SIZE = 64


def _compose_s5(perm_new: tuple[int, ...], state: list[int]) -> list[int]:
    return [state[perm_new[i]] for i in range(5)]


def generate_dyngraphexec_batch(
    batch_size: int,
    t_min: int,
    t_max: int,
    k_min: int,
    k_max: int,
    rng: random.Random,
    max_pad_len: int | None = None,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    seqs: list[list[int]] = []
    lbls: list[list[int]] = []
    n_nodes = 20
    sinks = [0, 1, 2, 3]

    for _ in range(batch_size):
        t_steps = rng.randint(t_min, t_max)
        k_hop = rng.randint(k_min, k_max)

        parent = {s: s for s in sinks}
        non_sinks = list(range(4, n_nodes))
        rng.shuffle(non_sinks)

        depth_of = {s: 0 for s in sinks}
        exact_k_nodes: list[int] = []
        ptr = 0
        n_chains = min(4, max(1, len(non_sinks) // max(1, k_hop)))
        for c_i in range(n_chains):
            cur = sinks[c_i % 4]
            for d in range(1, k_hop + 1):
                nd = non_sinks[ptr]
                ptr += 1
                parent[nd] = cur
                depth_of[nd] = d
                cur = nd
            exact_k_nodes.append(cur)

        avail = [u for u, d in depth_of.items() if d < k_hop] or list(sinks)
        while ptr < len(non_sinks):
            nd = non_sinks[ptr]
            ptr += 1
            p_u = rng.choice(avail)
            parent[nd] = p_u
            depth_of[nd] = depth_of[p_u] + 1
            if k_hop > 0 and depth_of[nd] < k_hop:
                avail.append(nd)
            if depth_of[nd] == k_hop:
                exact_k_nodes.append(nd)

        def _find_sink(u: int) -> int:
            while parent[u] != u:
                u = parent[u]
            return u

        edge_nodes = list(range(n_nodes))
        rng.shuffle(edge_nodes)

        toks = [DYN_BOS]
        for u in edge_nodes:
            toks.append(DYN_EDGE)
            toks.append(DYN_NODE_BASE + u)
            toks.append(DYN_NODE_BASE + parent[u])
        toks.append(DYN_SEP)

        state = [0, 1, 2, 3, 4]
        lb = [-100] * len(toks)
        for _ in range(t_steps):
            q_node = rng.choice(exact_k_nodes)
            sk = _find_sink(q_node)
            g_choices = [rng.randint(0, len(S5_GENS) - 1) for _ in range(4)]
            toks.append(DYN_STEP)
            lb.append(-100)
            toks.append(DYN_NODE_BASE + q_node)
            lb.append(-100)
            toks.append(DYN_SEP)
            lb.append(DYN_NODE_BASE + sk)
            for g_i in g_choices:
                toks.append(DYN_GEN_BASE + g_i)
                lb.append(-100)
            state = _compose_s5(S5_GENS[g_choices[sk]], state)
            toks.append(DYN_ANS)
            lb.append(-100)
            toks.append(DYN_SEP)
            lb.append(DYN_VAL_BASE + state[0])

        toks.append(DYN_EOS)
        lb.append(-100)
        seqs.append(toks)
        lbls.append(lb)

    m_len = max_pad_len if max_pad_len is not None else max(len(s) for s in seqs)
    inp_t = torch.full((batch_size, m_len), DYN_PAD, dtype=torch.long)
    lbl_t = torch.full((batch_size, m_len), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, lbls)):
        inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        lbl_t[i, : len(l)] = torch.tensor(l, dtype=torch.long)
    return inp_t, lbl_t


@torch.no_grad()
def eval_dyngraphexec_cell(
    model: NativeLoop2DForCausalLM,
    t_steps: int,
    k_hop: int,
    loop_passes: int,
    device: torch.device,
    wire_cut: bool = False,
    n_eval: int = 256,
    seed: int = 9001,
) -> dict[str, float]:
    model.eval()
    rng = random.Random(seed + t_steps * 31 + k_hop * 131)
    bs = 64
    exact_seq = 0
    tok_acc_sum = 0
    tot = 0
    for off in range(0, n_eval, bs):
        cur_b = min(bs, n_eval - off)
        inp, lbl = generate_dyngraphexec_batch(cur_b, t_steps, t_steps, k_hop, k_hop, rng)
        inp = inp.to(device)
        lbl = lbl.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp, loop_passes=loop_passes, wire_cut=wire_cut)["logits"]
        preds = logits[:, :-1, :].argmax(dim=-1)
        targets = lbl[:, 1:]
        for b_i in range(cur_b):
            s5_mask = targets[b_i] >= DYN_VAL_BASE
            ptr_mask = (targets[b_i] >= DYN_NODE_BASE) & (targets[b_i] < DYN_GEN_BASE)
            p_vals = preds[b_i][s5_mask]
            t_vals = targets[b_i][s5_mask]
            p_ptr = preds[b_i][ptr_mask]
            t_ptr = targets[b_i][ptr_mask]
            if p_vals.numel() > 0 and int(p_vals[-1].item()) == int(t_vals[-1].item()):
                exact_seq += 1
            tok_acc_sum += int((p_vals == t_vals).sum().item())
            ptr_acc_sum = ptr_acc_sum + int((p_ptr == t_ptr).sum().item()) if "ptr_acc_sum" in locals() else int((p_ptr == t_ptr).sum().item())
            tot += 1
    return {
        "exact_acc_pct": round(100.0 * exact_seq / max(1, tot), 2),
        "all_step_acc_pct": round(100.0 * tok_acc_sum / max(1, t_steps * tot), 2),
        "khop_deref_acc_pct": round(100.0 * (ptr_acc_sum if "ptr_acc_sum" in locals() else 0) / max(1, t_steps * tot), 2),
    }


class CharAsciiTokenizer:
    """Lossless 48-token Atomic Python-Lexer Tokenizer: `decode(encode(code)) == code` byte-for-byte!"""

    SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<TR_100>", "<TR_50>", "<TR_25>", "<TR_0>", "<OUT>"]
    ATOMS = [
        "ANS:", " -> ", "; ", " # L", "\n", " = ", ", ", " < ", ": ",
        "if ", "a", "L", "[", "]", ":", ",",
        "10", "11", "12", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", " ",
    ]

    def __init__(self):
        self.tok2id: dict[str, int] = {s: i for i, s in enumerate(self.SPECIALS)}
        for atm in self.ATOMS:
            self.tok2id[atm] = len(self.tok2id)
        self.id2tok = {v: k for k, v in self.tok2id.items()}
        self.vocab_size = ((len(self.tok2id) + 15) // 16) * 16
        self._sorted_atoms = sorted(self.ATOMS, key=len, reverse=True)

    def lex(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for atm in self._sorted_atoms:
                if text.startswith(atm, i):
                    out.append(self.tok2id[atm])
                    i += len(atm)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Unexpected char at {i}: {text[i:i+10]!r}")
        return out

    def encode_with_tag(self, tag: str, code_prompt: str, response: str) -> tuple[list[int], list[int]]:
        prefix_ids = [self.tok2id["<BOS>"], self.tok2id[tag]] + self.lex(code_prompt) + [self.tok2id["<OUT>"]]
        resp_ids = self.lex(response) + [self.tok2id["<EOS>"]]
        full = prefix_ids + resp_ids
        labels = [-100] * len(prefix_ids) + resp_ids
        return full, labels

    def decode(self, ids: list[int]) -> str:
        out = []
        for idx in ids:
            t = self.id2tok.get(idx, "")
            if t == "<EOS>":
                break
            if t not in self.SPECIALS:
                out.append(t)
        return "".join(out)


def generate_real_python_sample(n_ops: int, trace_mode: str, rng: random.Random) -> tuple[str, str, str]:
    init_a = [0, 1, 2, 3, 4]
    rng.shuffle(init_a)
    lines = [f"a = [{init_a[0]}, {init_a[1]}, {init_a[2]}, {init_a[3]}, {init_a[4]}]"]
    a = list(init_a)
    traces: list[str] = []

    for step_idx in range(1, n_ops + 1):
        op = rng.randint(0, 2)
        i, j, k = rng.sample(range(5), 3)
        if op == 0:
            stmt = f"a[{i}], a[{j}] = a[{j}], a[{i}]"
        elif op == 1:
            thr = rng.randint(1, 4)
            stmt = f"if a[{k}] < {thr}: a[{i}], a[{j}] = a[{j}], a[{i}]"
        else:
            stmt = f"a[{i}], a[{j}], a[{k}] = a[{j}], a[{k}], a[{i}]"
        lines.append(f"{stmt} # L{step_idx}")
        loc: dict[str, Any] = {"a": a}
        exec(stmt, {}, loc)
        a = loc["a"]
        traces.append(f"L{step_idx}:{a[0]},{a[1]},{a[2]},{a[3]},{a[4]}")

    code_str = "\n".join(lines) + "\n"
    final_ans = f"ANS:{a[0]},{a[1]},{a[2]},{a[3]},{a[4]}"

    if trace_mode == "<TR_100>":
        kept = traces
    elif trace_mode == "<TR_50>":
        kept = [traces[idx] for idx in range(len(traces)) if (idx + 1) % 2 == 0]
    elif trace_mode == "<TR_25>":
        kept = [traces[idx] for idx in range(len(traces)) if (idx + 1) % 4 == 0]
    else:
        kept = []

    resp_str = ("; ".join(kept) + " -> " + final_ans) if kept else final_ans
    return code_str, resp_str, final_ans


def run_dyngraphexec_worker(
    tag: str,
    variant: str,
    out_dir: Path,
    beta_max: float = 2.0,
    deep_supervision: bool = True,
    steps: int = 3400,
    batch_size: int = 64,
    lr: float = 1.2e-3,
) -> None:
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2027)
    cfg = NativeLoop2DConfig(
        vocab_size=DYN_VOCAB_SIZE,
        d_model=512,
        n_heads=8,
        n_kv_heads=4,
        head_dim=64,
        deltanet_heads=8,
        deltanet_head_dim=64,
        core_layers=6,
        default_loop_passes=4,
        swa_window=16,
        beta_max=beta_max,
        variant=variant,  # type: ignore[arg-type]
        deep_supervision=deep_supervision,
        adj_kl_weight=0.15 if deep_supervision else 0.0,
    )
    model = NativeLoop2DForCausalLM(cfg).to(device=device)
    n_params = model.num_parameters()
    print(f"[{tag}] Start DynGraphExec training | variant={variant} params={n_params/1e6:.2f}M beta_max={beta_max} deep_sup={deep_supervision}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(202700 + hash(tag) % 997)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if step <= 150:
            cur_lr = lr * (step / 150.0)
        else:
            prog = (step - 150) / max(1, steps - 150)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if step <= 500:
            t_lo, t_hi, k_lo, k_hi = 2, 8, 0, 1
        elif step <= 1200:
            t_lo, t_hi, k_lo, k_hi = 4, 12, 1, 2
        else:
            t_lo, t_hi, k_lo, k_hi = 4, 16, 1, 4
        p_cur = rng.choice([3, 4, 5, 6]) if (model.is_looped_arch and deep_supervision and step > 1000) else 4
        inp, lbl = generate_dyngraphexec_batch(batch_size, t_min=t_lo, t_max=t_hi, k_min=k_lo, k_max=k_hi, rng=rng)
        inp = inp.to(device, non_blocking=True)
        lbl = lbl.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inp, labels=lbl, loop_passes=p_cur)["loss"]
        assert isinstance(loss, torch.Tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            id_res = eval_dyngraphexec_cell(model, t_steps=16, k_hop=3, loop_passes=4, device=device, n_eval=128)
            ood_t = eval_dyngraphexec_cell(model, t_steps=48, k_hop=3, loop_passes=4, device=device, n_eval=128)
            ood_p = eval_dyngraphexec_cell(model, t_steps=16, k_hop=6, loop_passes=8, device=device, n_eval=128)
            ood_2d = eval_dyngraphexec_cell(model, t_steps=48, k_hop=6, loop_passes=8, device=device, n_eval=128)
            print(
                f"[{tag} step {step}/{steps} ({time.perf_counter()-t0:.0f}s)] loss={loss.item():.4f} | "
                f"ID(T16,k3@P4)={id_res['exact_acc_pct']:.1f}% | OOD_T(T48,k3@P4)={ood_t['exact_acc_pct']:.1f}% | "
                f"OOD_k(T16,k6@P8)={ood_p['exact_acc_pct']:.1f}% | OOD_2D(T48,k6@P8)={ood_2d['exact_acc_pct']:.1f}%",
                flush=True,
            )

    grid_results: dict[str, Any] = {
        "tag": tag,
        "variant": variant,
        "params": n_params,
        "beta_max": beta_max,
        "deep_supervision": deep_supervision,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "phase_grid_t_by_khop": {},
        "depth_scaling_at_t32_k6": {},
        "wire_cut_audit": {},
    }
    for t_ev in (8, 16, 32, 48, 64):
        for k_ev in (1, 2, 3, 5, 7):
            p_use = min(10, max(4, k_ev + 2)) if model.is_looped_arch else 1
            res = eval_dyngraphexec_cell(model, t_steps=t_ev, k_hop=k_ev, loop_passes=p_use, device=device, n_eval=256)
            grid_results["phase_grid_t_by_khop"][f"T{t_ev}_k{k_ev}_P{p_use}"] = res

    if model.is_looped_arch:
        for p_ev in (1, 2, 4, 6, 8, 10):
            grid_results["depth_scaling_at_t32_k6"][f"P{p_ev}"] = eval_dyngraphexec_cell(
                model, t_steps=32, k_hop=6, loop_passes=p_ev, device=device, n_eval=256
            )
        for p_wc in (2, 4, 8):
            on_r = eval_dyngraphexec_cell(model, t_steps=32, k_hop=5, loop_passes=p_wc, device=device, wire_cut=False, n_eval=256)
            off_r = eval_dyngraphexec_cell(model, t_steps=32, k_hop=5, loop_passes=p_wc, device=device, wire_cut=True, n_eval=256)
            grid_results["wire_cut_audit"][f"P{p_wc}"] = {"2d_on": on_r, "wire_cut": off_r}

    torch.save(model.state_dict(), out_dir / f"{tag}.pt")
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(grid_results, indent=2))
    print(f"[{tag}] SEALED -> {out_dir / f'{tag}_summary.json'}", flush=True)


def run_pysilent_worker(
    tag: str,
    variant: str,
    out_dir: Path,
    steps: int = 3200,
    batch_size: int = 64,
    lr: float = 1.2e-3,
) -> None:
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = CharAsciiTokenizer()
    torch.manual_seed(2028)
    cfg = NativeLoop2DConfig(
        vocab_size=tok.vocab_size,
        d_model=512,
        n_heads=8,
        n_kv_heads=4,
        head_dim=64,
        deltanet_heads=8,
        deltanet_head_dim=64,
        core_layers=6,
        default_loop_passes=4,
        swa_window=512,
        beta_max=2.0,
        variant=variant,  # type: ignore[arg-type]
        deep_supervision=True,
        adj_kl_weight=0.15,
    )
    model = NativeLoop2DForCausalLM(cfg).to(device=device)
    n_params = model.num_parameters()
    print(f"[{tag}] Start PySilent-CoT training | variant={variant} params={n_params/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(202800 + hash(tag) % 997)
    modes = ["<TR_100>", "<TR_50>", "<TR_25>", "<TR_0>"]
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if step <= 150:
            cur_lr = lr * (step / 150.0)
        else:
            prog = (step - 150) / max(1, steps - 150)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if step < 700:
            probs_m = [0.35, 0.25, 0.20, 0.20]
            op_lo, op_hi = 1, 4
        elif step < 1500:
            probs_m = [0.25, 0.25, 0.25, 0.25]
            op_lo, op_hi = 3, 9
        else:
            probs_m = [0.20, 0.20, 0.25, 0.35]
            op_lo, op_hi = 6, 16

        seqs, lbls = [], []
        for _ in range(batch_size):
            n_ops = rng.randint(op_lo, op_hi)
            m_tag = rng.choices(modes, weights=probs_m, k=1)[0]
            c_str, r_str, _ = generate_real_python_sample(n_ops, m_tag, rng)
            f_ids, l_ids = tok.encode_with_tag(m_tag, c_str, r_str)
            seqs.append(f_ids)
            lbls.append(l_ids)
        max_l = max(len(x) for x in seqs)
        inp_t = torch.zeros((batch_size, max_l), dtype=torch.long)
        lbl_t = torch.full((batch_size, max_l), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, lbls)):
            inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            lbl_t[i, : len(l)] = torch.tensor(l, dtype=torch.long)

        inp_t = inp_t.to(device, non_blocking=True)
        lbl_t = lbl_t.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inp_t, labels=lbl_t, loop_passes=4)["loss"]
        assert isinstance(loss, torch.Tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 400 == 0 or step == steps:
            print(f"[{tag} step {step}/{steps} ({time.perf_counter()-t0:.0f}s)] loss={loss.item():.4f}", flush=True)

    model_bf16 = model.to(dtype=torch.bfloat16).eval()
    eval_rng = random.Random(77777)
    test_cases = [generate_real_python_sample(16, "<TR_100>", eval_rng)[0] for _ in range(80)]
    gt_answers = []
    for code_s in test_cases:
        loc: dict[str, Any] = {}
        exec(code_s, {}, loc)
        a_v = loc["a"]
        gt_answers.append(f"ANS:{a_v[0]},{a_v[1]},{a_v[2]},{a_v[3]},{a_v[4]}")

    summary: dict[str, Any] = {"tag": tag, "variant": variant, "params": n_params, "regimes": {}}
    eos_id = tok.tok2id["<EOS>"]

    if model.is_looped_arch:
        eng = AntiDiagonal2DWavefrontEngine(
            model_bf16, loop_passes=4, max_seq_len=1024, enable_shadow_branch=True, use_cuda_graph=True, device=device, dtype=torch.bfloat16
        )
        for m_tag in modes:
            correct = 0
            tot_gen_toks = 0
            tot_ticks = 0
            tot_wall_s = 0.0
            acc_p_sum = 0
            acc_s_sum = 0
            rej_sum = 0
            max_new = 220 if m_tag == "<TR_100>" else (120 if m_tag == "<TR_50>" else (68 if m_tag == "<TR_25>" else 16))
            for code_s, gt_ans in zip(test_cases, gt_answers):
                p_ids = [tok.tok2id["<BOS>"], tok.tok2id[m_tag]] + tok.lex(code_s) + [tok.tok2id["<OUT>"]]
                st = eng.decode_anti_diagonal_wavefront(p_ids, max_new_tokens=max_new, temperature=0.0)
                emitted = st.tokens[: st.tokens.index(eos_id) + 1] if eos_id in st.tokens else st.tokens
                pred_str = tok.decode(emitted)
                if pred_str.endswith(gt_ans):
                    correct += 1
                frac = max(1, len(emitted)) / max(1, len(st.tokens))
                tot_gen_toks += len(emitted)
                tot_ticks += int(round(st.total_core_ticks * frac))
                tot_wall_s += st.wall_time_s * frac
                acc_p_sum += st.accepted_primary
                acc_s_sum += st.accepted_shadow
                rej_sum += st.rejected_full
            tot_ver = max(1, acc_p_sum + acc_s_sum + rej_sum)
            summary["regimes"][m_tag] = {
                "exact_acc_pct": round(100.0 * correct / len(test_cases), 2),
                "mean_emitted_tokens": round(tot_gen_toks / len(test_cases), 1),
                "mean_wall_ms_per_prob": round(1000.0 * tot_wall_s / len(test_cases), 2),
                "wavefront_primary_accept_pct": round(100.0 * acc_p_sum / tot_ver, 2),
                "wavefront_combined_accept_pct": round(100.0 * (acc_p_sum + acc_s_sum) / tot_ver, 2),
                "mean_ticks_per_token": round(tot_ticks / max(1, tot_gen_toks), 3),
            }
            print(f"[{tag} {m_tag}] {summary['regimes'][m_tag]}", flush=True)
    else:
        for m_tag in modes:
            correct = 0
            tot_gen_toks = 0
            max_new = 220 if m_tag == "<TR_100>" else (120 if m_tag == "<TR_50>" else (68 if m_tag == "<TR_25>" else 16))
            torch.cuda.synchronize()
            t_w0 = time.perf_counter()
            for code_s, gt_ans in zip(test_cases, gt_answers):
                cur_ids = [tok.tok2id["<BOS>"], tok.tok2id[m_tag]] + tok.lex(code_s) + [tok.tok2id["<OUT>"]]
                emitted = []
                for _ in range(max_new):
                    x_in = torch.tensor([cur_ids], dtype=torch.long, device=device)
                    nxt = int(model_bf16(x_in)["logits"][0, -1].argmax().item())
                    emitted.append(nxt)
                    cur_ids.append(nxt)
                    if nxt == eos_id:
                        break
                tot_gen_toks += len(emitted)
                if tok.decode(emitted).endswith(gt_ans):
                    correct += 1
            torch.cuda.synchronize()
            wall_tot = time.perf_counter() - t_w0
            summary["regimes"][m_tag] = {
                "exact_acc_pct": round(100.0 * correct / len(test_cases), 2),
                "mean_emitted_tokens": round(tot_gen_toks / len(test_cases), 1),
                "mean_wall_ms_per_prob": round(1000.0 * wall_tot / len(test_cases), 2),
            }
            print(f"[{tag} {m_tag}] {summary['regimes'][m_tag]}", flush=True)

    torch.save(model.state_dict(), out_dir / f"{tag}.pt")
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{tag}] SEALED -> {out_dir / f'{tag}_summary.json'}", flush=True)


def run_worker(worker_id: int, out_dir: Path) -> None:
    if worker_id == 0:
        run_dyngraphexec_worker("dyn_loop2d", "loop_2d", out_dir, beta_max=2.0, deep_supervision=True)
    elif worker_id == 1:
        run_dyngraphexec_worker("dyn_1d_loop", "1d_loop", out_dir, beta_max=2.0, deep_supervision=True)
    elif worker_id == 2:
        run_dyngraphexec_worker("dyn_1d_isoflop_deltanet", "1d_isoflop_deltanet", out_dir, beta_max=2.0, deep_supervision=False)
    elif worker_id == 3:
        run_dyngraphexec_worker("dyn_1d_isoflop_attn", "1d_isoflop_attn", out_dir, beta_max=2.0, deep_supervision=False)
    elif worker_id == 4:
        run_dyngraphexec_worker("dyn_loop2d_no_deepsup", "loop_2d", out_dir, beta_max=2.0, deep_supervision=False, steps=1800)
        run_dyngraphexec_worker("dyn_loop2d_beta1", "loop_2d", out_dir, beta_max=1.0, deep_supervision=True, steps=1800)
    elif worker_id == 5:
        run_pysilent_worker("pysilent_loop2d", "loop_2d", out_dir)
    elif worker_id == 6:
        run_pysilent_worker("pysilent_1d_loop", "1d_loop", out_dir)
    elif worker_id == 7:
        run_pysilent_worker("pysilent_1d_isoflop_deltanet", "1d_isoflop_deltanet", out_dir)
    else:
        raise ValueError(f"Invalid worker_id {worker_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", type=int, default=-1)
    ap.add_argument("--launch-all", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("/dev/shm/loop2d/runs/stage0_native_2d"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.launch_all:
        procs = []
        for g in range(8):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="4")
            log_f = open(args.out_dir / f"worker_gpu{g}.log", "w")
            p = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-id", str(g), "--out-dir", str(args.out_dir)],
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            procs.append((g, p))
            print(f"[stage0-a1] Launched GPU {g} worker pid={p.pid} -> {args.out_dir}/worker_gpu{g}.log", flush=True)
        for g, p in procs:
            rc = p.wait()
            print(f"[stage0-a1] GPU {g} finished rc={rc}", flush=True)
    else:
        assert 0 <= args.worker_id <= 7
        run_worker(args.worker_id, args.out_dir)


if __name__ == "__main__":
    main()
