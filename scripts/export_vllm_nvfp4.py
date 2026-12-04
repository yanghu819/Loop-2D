#!/usr/bin/env python3
"""Export a trained HF BF16 `TML-d24-varloop` + `2D-AttnRes` checkpoint to Official Day-0 vLLM NVFP4+MXFP8.

Converts 100% of trained `L0..23` parameters, embeddings, norms, unembed (`lm_head`),
AttnRes queries, cross-pass queries, and low-rank message controllers into the exact
19 GB Official `NVFP4 + MXFP8` single-safetensor format used by Day-0 `vLLM`
(`vllm.models.inkling2.nvidia` Humming + FlashAttention + fused Triton `sconv`/`attn_res`),
and bundles `attnres_2d_extra.pt` so `vllm serve <out_dir>` activates `2D-AttnRes` out-of-the-box.

Example:
    python scripts/export_vllm_nvfp4.py \
        --base-nvfp4 /path/to/TML-d24-varloop-research \
        --hf-dir /path/to/loop2d_p2/ckpt_final \
        --out-dir /path/to/loop2d_p2_nvfp4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch


@torch.no_grad()
def quantize_nvfp4_gpu(w_bf16: torch.Tensor, device: torch.device):
    """Exact official Inkling2 NVFP4 quantization on GPU (block=16 E2M1 + FP8 E4M3 block scales)."""
    w = w_bf16.to(device=device, dtype=torch.float32)
    e_cnt, m_dim, k_dim = w.shape
    denom = torch.tensor([2688.0], dtype=torch.float32)
    amax = w.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    outer = amax / 2688.0
    wb = w.view(e_cnt, m_dim, k_dim // 16, 16)
    blk_max = wb.abs().amax(dim=-1)
    sc_f32 = (blk_max / (6.0 * outer[:, None, None])).clamp(max=448.0)
    sc_fp8 = sc_f32.to(torch.float8_e4m3fn)
    eff_scale = (sc_fp8.float() * outer[:, None, None]).clamp_min(1e-12)
    q_norm = (wb / eff_scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    sign = (q_norm < 0).to(torch.uint8) << 3
    a = q_norm.abs()
    code = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    nib = (sign | code).view(e_cnt, m_dim, k_dim // 2, 2)
    packed = nib[..., 0] | (nib[..., 1] << 4)
    return packed.cpu().contiguous(), sc_fp8.cpu().contiguous(), amax.cpu().contiguous(), denom


@torch.no_grad()
def quantize_mxfp8_gpu(w_bf16: torch.Tensor, device: torch.device):
    """Exact official Inkling2 MXFP8 quantization on GPU (block=32 E8M0 + FP8 E4M3 weights)."""
    w = w_bf16.to(device=device, dtype=torch.float32)
    e_cnt, m_dim, k_dim = w.shape
    wb = w.view(e_cnt, m_dim, k_dim // 32, 32)
    bmax = wb.abs().amax(dim=-1).clamp_min(1e-12)
    e8m0 = (torch.ceil(torch.log2(bmax / 448.0)).to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    sv = torch.ldexp(torch.ones_like(e8m0, dtype=torch.float32), e8m0.to(torch.int32) - 127)
    q_fp8 = (wb / sv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(e_cnt, m_dim, k_dim)
    return q_fp8.cpu().contiguous(), e8m0.cpu().contiguous()


def load_hf_state_dict(hf_dir: Path) -> dict[str, torch.Tensor]:
    idx = json.loads((hf_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, sh in idx.items():
        by_shard.setdefault(sh, []).append(k)
    out: dict[str, torch.Tensor] = {}
    for sh, keys in by_shard.items():
        with safe_open(str(hf_dir / sh), framework="pt", device="cpu") as f:
            for k in keys:
                out[k] = f.get_tensor(k)
    return out


def convert_hf_dir_to_nvfp4(
    base_nvfp4: Path, hf_dir: Path, out_dir: Path, device: torch.device, keep_base_experts: bool = False
) -> None:
    t0 = time.time()
    base_sf = base_nvfp4 / "model-00001-of-00001.safetensors"
    if not base_sf.is_file():
        raise FileNotFoundError(f"Official NVFP4 safetensors not found: {base_sf}")

    print(f"[export_nvfp4] Loading official 19 GB NVFP4 template from {base_sf}...", flush=True)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(base_sf), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    print(f"[export_nvfp4] Loading trained HF BF16 weights from {hf_dir}...", flush=True)
    hf = load_hf_state_dict(hf_dir)
    updated = 0
    quantized_nvfp4 = 0
    quantized_mxfp8 = 0
    mapped_hf: set[str] = set()

    def put(off_k: str, t: torch.Tensor, hf_k: str | None = None) -> None:
        nonlocal updated
        assert off_k in tensors, f"Missing official key: {off_k}"
        dst_t = tensors[off_k]
        if tuple(t.shape) != tuple(dst_t.shape):
            if t.ndim == 2 and tuple(t.t().shape) == tuple(dst_t.shape):
                t = t.t()
            elif t.ndim == 3 and t.shape[1] == 1 and tuple(t.squeeze(1).t().shape) == tuple(dst_t.shape):
                t = t.squeeze(1).t()
            elif off_k == "model.llm.unembed.weight" and t.ndim == 2 and t.shape[1] == dst_t.shape[1] and t.shape[0] <= dst_t.shape[0]:
                merged = dst_t.clone()
                merged[: t.shape[0]] = t.to(dtype=dst_t.dtype)
                t = merged
            else:
                raise AssertionError(f"Shape mismatch {off_k}: {t.shape} vs {dst_t.shape}")
        if dst_t.dtype == torch.float32:
            t_f32 = t.float().cpu()
            dst_cpu = dst_t.cpu()
            t_bf16_f32 = t.to(torch.bfloat16).float().cpu()
            unchanged = (t_f32 == dst_cpu) | (
                (t_f32 == t_bf16_f32) & (t_bf16_f32 == dst_cpu.to(torch.bfloat16).float())
            )
            if bool(unchanged.all()):
                if hf_k:
                    mapped_hf.add(hf_k)
                return
            if bool(unchanged.any()):
                t_f32 = torch.where(unchanged, dst_cpu, t_f32)
            tensors[off_k] = t_f32.contiguous()
            updated += 1
            if hf_k:
                mapped_hf.add(hf_k)
            return
        tensors[off_k] = t.to(dtype=dst_t.dtype).cpu().contiguous()
        updated += 1
        if hf_k:
            mapped_hf.add(hf_k)

    # Global non-layer trained keys (embed, embed_norm, final norm, unembed/lm_head, queries)
    for hk, ok in [
        ("model.embed_tokens.weight", "model.llm.embed.weight"),
        ("model.embed_tokens.embed_norm.weight", "model.llm.embed_norm.weight"),
        ("model.norm.weight", "model.llm.norm.weight"),
        ("lm_head.weight", "model.llm.unembed.weight"),
        ("model.final_input.query", "model.llm.attn_res.output_query"),
    ]:
        if hk in hf and ok in tensors:
            put(ok, hf[hk], hk)

    if "model.message_input.query" in hf:
        mq = hf["model.message_input.query"]
        put("model.llm.middle_cycle_cross_pass_queries", mq[:, [0, 3], :].reshape(24, -1))
        put("model.llm.middle_cycle_cross_pass_kv_queries", mq[:, [1, 2], :].reshape(24, -1))
        mapped_hf.add("model.message_input.query")

    # All 24 decoder layers (Prelude L0..5, Core L6..17, Coda L18..23)
    for i in range(24):
        hp = f"model.layers.{i}"
        op = f"model.llm.layers.{i}"
        pairs = [
            (f"{hp}.self_attn.q_proj.linear.weight", f"{op}.attn.wq_du.weight"),
            (f"{hp}.self_attn.k_proj.linear.weight", f"{op}.attn.wk_dv.weight"),
            (f"{hp}.self_attn.v_proj.linear.weight", f"{op}.attn.wv_dv.weight"),
            (f"{hp}.self_attn.o_proj.linear.weight", f"{op}.attn.wo_ud.weight"),
            (f"{hp}.self_attn.o_proj.gate_proj.weight", f"{op}.attn.gate_attn.weight"),
            (f"{hp}.self_attn.q_proj.norm.scale", f"{op}.attn.q_l2_clip.scale"),
            (f"{hp}.self_attn.relative_position_bias.norm.scale", f"{op}.attn.rel_l2_clip.scale"),
            (f"{hp}.self_attn.relative_position_bias.linear.weight", f"{op}.attn.wr_du.weight"),
            (f"{hp}.self_attn.relative_position_bias.proj", f"{op}.attn.rel_logits_proj.proj"),
            (f"{hp}.self_attn.sink_proj.weight", f"{op}.attn.attn_sink_proj.weight"),
            (f"{hp}.self_attn.k_proj.sconv.conv1d.weight", f"{op}.attn.k_sconv.weight"),
            (f"{hp}.self_attn.v_proj.sconv.conv1d.weight", f"{op}.attn.v_sconv.weight"),
            (f"{hp}.self_attn.k_proj.sconv.static_weight", f"{op}.attn.k_sconv.static_w"),
            (f"{hp}.self_attn.k_proj.sconv.weight_proj.weight", f"{op}.attn.k_sconv.weight_proj"),
            (f"{hp}.self_attn.v_proj.sconv.static_weight", f"{op}.attn.v_sconv.static_w"),
            (f"{hp}.self_attn.v_proj.sconv.weight_proj.weight", f"{op}.attn.v_sconv.weight_proj"),
            (f"{hp}.post_attention_convolution.conv1d.weight", f"{op}.attn_sconv.weight"),
            (f"{hp}.post_mlp_convolution.conv1d.weight", f"{op}.mlp_sconv.weight"),
            (f"{hp}.mlp.gate.weight", f"{op}.mlp.gate.weight"),
            (f"{hp}.mlp.gate.e_score_correction_bias", f"{op}.mlp.gate.bias"),
            (f"{hp}.post_attention_layernorm.weight", f"{op}.mlp_norm.weight"),
            (f"{hp}.input_layernorm.weight", f"{op}.attn_norm.weight"),
            (f"{hp}.q_input_layernorm.weight", f"{op}.q_input_norm.weight"),
            (f"{hp}.k_input_layernorm.weight", f"{op}.k_input_norm.weight"),
            (f"{hp}.v_input_layernorm.weight", f"{op}.v_input_norm.weight"),
            (f"{hp}.mlp_input.query", f"model.llm.attn_res.mlp_queries.{i}"),
        ]
        if i > 0:
            pairs.append((f"{hp}.attention_input.query", f"model.llm.attn_res.attn_queries.{i - 1}"))

        for hk, ok in pairs:
            if hk in hf and ok in tensors:
                put(ok, hf[hk], hk)

        for h_mg, o_mg in [
            ("q_message_gate", "attn"),
            ("k_message_gate", "k"),
            ("v_message_gate", "v"),
            ("mlp_message_gate", "mlp"),
        ]:
            for h_sub, o_sub in [
                ("down_proj.weight", "down_weight"),
                ("forget_gate_proj.weight", "forget_weight"),
                ("message_gate_proj.weight", "gain_weight"),
            ]:
                hk = f"{hp}.{h_mg}.{h_sub}"
                ok = f"{op}.controllers.{o_mg}.{o_sub}"
                if hk in hf and ok in tensors:
                    put(ok, hf[hk], hk)

        # MoE experts: HF gate_up_proj [E, 2, I, K] -> Official vLLM interleaved [E, I, 2, K]
        for hk, ok_base, is_w13 in [
            (f"{hp}.mlp.experts.gate_up_proj", f"{op}.mlp.experts.w13_weight", True),
            (f"{hp}.mlp.experts.down_proj", f"{op}.mlp.experts.w2_weight", False),
        ]:
            if hk in hf:
                if keep_base_experts:
                    mapped_hf.add(hk)
                    continue
                w_src = hf[hk]
                if is_w13:
                    e_cnt, m_dim, k_dim = w_src.shape
                    w_src = w_src.view(e_cnt, 2, m_dim // 2, k_dim).transpose(1, 2).reshape(e_cnt, m_dim, k_dim).contiguous()
                if tensors[ok_base].dtype == torch.uint8:
                    u8, sc, am, dn = quantize_nvfp4_gpu(w_src, device)
                    if i in (0, 6, 17) and is_w13:
                        c_sc = torch.nn.functional.cosine_similarity(
                            tensors[ok_base + "_scale"].float().flatten(), sc.float().flatten(), dim=0
                        ).item()
                        assert c_sc > 0.98, f"Sanity fail {ok_base}_scale cos={c_sc:.4f} (expected >0.98)"
                    put(ok_base, u8, hk)
                    put(ok_base + "_scale", sc)
                    put(ok_base + "_amax", am)
                    put(ok_base + "_outer_scale_denominator", dn)
                    quantized_nvfp4 += 1
                elif tensors[ok_base].dtype == torch.float8_e4m3fn:
                    q8, sc8 = quantize_mxfp8_gpu(w_src, device)
                    if i == 20 and is_w13:
                        c_w = torch.nn.functional.cosine_similarity(
                            tensors[ok_base].float().flatten(), q8.float().flatten(), dim=0
                        ).item()
                        assert c_w > 0.98, f"Sanity fail {ok_base} cos={c_w:.4f} (expected >0.98)"
                    put(ok_base, q8, hk)
                    put(ok_base + "_scale", sc8)
                    quantized_mxfp8 += 1
                else:
                    put(ok_base, w_src, hk)

    unmapped = sorted(k for k in hf if k not in mapped_hf)
    assert not unmapped, f"Unmapped HF keys ({len(unmapped)}): {unmapped[:10]}"

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(base_nvfp4):
        if fn.startswith(".") or fn in ("model-00001-of-00001.safetensors", "mtp.safetensors", "READY"):
            continue
        src_p = (base_nvfp4 / fn).resolve()
        dst = out_dir / fn
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src_p.is_dir():
            shutil.copytree(src_p, dst)
        else:
            shutil.copy2(src_p, dst)

    save_file(tensors, str(out_dir / "model-00001-of-00001.safetensors"))
    extra_src = hf_dir / "attnres_2d_extra.pt"
    if extra_src.is_file():
        ex_payload = torch.load(extra_src, map_location="cpu", weights_only=False)
        ex_st = ex_payload["attnres_2d_state"] if ("attnres_2d_state" in ex_payload) else ex_payload
        if str(ex_payload.get("mode", "")) != "std" and bool(ex_st):
            shutil.copy2(extra_src, out_dir / "attnres_2d_extra.pt")
    print(
        f"[export_nvfp4] Done in {time.time() - t0:.1f}s | updated={updated} tensors "
        f"({quantized_nvfp4} NVFP4 + {quantized_mxfp8} MXFP8 blocks, 0 unmapped keys) -> {out_dir}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained HF BF16 TML-d24-varloop + 2D-AttnRes to Day-0 vLLM NVFP4")
    ap.add_argument("--base-nvfp4", type=Path, required=True, help="Official 19 GB NVFP4 TML-d24-varloop-research dir")
    ap.add_argument("--hf-dir", type=Path, required=True, help="Trained HF BF16 checkpoint directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output NVFP4 directory for vLLM")
    ap.add_argument("--keep-base-experts", action="store_true", help="Keep exact calibrated base NVFP4/MXFP8 expert weights while exporting all BF16/FP32 layers & queries")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    convert_hf_dir_to_nvfp4(args.base_nvfp4, args.hf_dir, args.out_dir, dev, keep_base_experts=args.keep_base_experts)


if __name__ == "__main__":
    main()
