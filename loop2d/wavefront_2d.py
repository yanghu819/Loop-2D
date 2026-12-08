"""Zero-Copy Ring-Buffer Static CUDA-Graph Anti-Diagonal 2D Wavefront Engine for Native Loop-2D."""
from __future__ import annotations

from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

from loop2d.native_loop2d import (
    CausalAttention2DLayer,
    GatedDeltaNet2DLayer,
    NativeLoop2DForCausalLM,
)


@dataclass
class WavefrontStats:
    tokens: list[int]
    num_generated: int
    total_core_ticks: int
    accepted_primary: int
    accepted_shadow: int
    rejected_full: int
    wall_time_s: float

    @property
    def tok_per_s(self) -> float:
        return self.num_generated / max(1e-9, self.wall_time_s)

    @property
    def ticks_per_token(self) -> float:
        return self.total_core_ticks / max(1, self.num_generated)

    @property
    def primary_accept_rate(self) -> float:
        tot = self.accepted_primary + self.accepted_shadow + self.rejected_full
        return self.accepted_primary / max(1, tot)

    @property
    def combined_accept_rate(self) -> float:
        tot = self.accepted_primary + self.accepted_shadow + self.rejected_full
        return (self.accepted_primary + self.accepted_shadow) / max(1, tot)


def _sample_from_probs(probs: torch.Tensor, rng: torch.Generator | None = None) -> int:
    probs_c = probs.clamp(min=0.0)
    s = float(probs_c.sum().item())
    if s <= 1e-12:
        return int(probs.argmax().item())
    probs_n = probs_c / s
    return int(torch.multinomial(probs_n, num_samples=1, generator=rng).item())


class AntiDiagonal2DWavefrontEngine:
    def __init__(
        self,
        model: NativeLoop2DForCausalLM,
        loop_passes: int = 4,
        max_seq_len: int = 2048,
        enable_shadow_branch: bool = True,
        use_cuda_graph: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        assert model.is_looped_arch, "Anti-Diagonal 2D Wavefront requires a shared-core Looped architecture!"
        self.model = model.eval()
        self.cfg = model.cfg
        self.P = int(loop_passes)
        assert self.P >= 2
        self.max_seq_len = int(max_seq_len)
        if self.model.rope.cos_cached.shape[0] < self.max_seq_len + 16:
            self.model.rope._build_cache(self.max_seq_len + 16)
        self.enable_shadow = bool(enable_shadow_branch and self.P >= 3)

        p0 = next(model.parameters())
        self.device = torch.device(device) if device is not None else p0.device
        self.dtype = dtype if dtype is not None else p0.dtype
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        self.n_real_lanes = 2 if self.enable_shadow else 1
        self.scratch_lane = self.n_real_lanes
        self.total_lanes = self.n_real_lanes + 1
        self.M = self.P + (max(0, self.P - 2) if self.enable_shadow else 0)

        self.R_s = self.P + 4
        self.R_c = self.P + self.cfg.conv_kernel + 4

        self.delta_layer_map: dict[int, int] = {}
        self.attn_layer_map: dict[int, int] = {}
        n_delta, n_attn = 0, 0
        for idx, blk in enumerate(self.model.core):
            if blk.mixer_kind == "deltanet":
                self.delta_layer_map[idx] = n_delta
                n_delta += 1
            else:
                self.attn_layer_map[idx] = n_attn
                n_attn += 1
        self.n_delta = n_delta
        self.n_attn = n_attn

        inner_d = self.cfg.deltanet_heads * self.cfg.deltanet_head_dim
        self.s_rings = [
            torch.zeros(
                (self.total_lanes, self.P, self.R_s, self.cfg.deltanet_heads, self.cfg.deltanet_head_dim, self.cfg.deltanet_head_dim),
                dtype=torch.float32, device=self.device,
            )
            for _ in range(self.n_delta)
        ]
        self.c_rings = [
            torch.zeros((self.total_lanes, self.P, self.R_c, 3 * inner_d), dtype=self.dtype, device=self.device)
            for _ in range(self.n_delta)
        ]

        n_kv_slots = self.total_lanes * self.P
        self.k_caches = [
            torch.zeros((n_kv_slots, self.max_seq_len, self.cfg.n_kv_heads, self.cfg.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.n_attn)
        ]
        self.v_caches = [
            torch.zeros((n_kv_slots, self.max_seq_len, self.cfg.n_kv_heads, self.cfg.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.n_attn)
        ]

        self.h0_ring = torch.zeros((self.total_lanes, self.R_s, self.cfg.d_model), dtype=self.dtype, device=self.device)
        self.h_vert_ring = torch.zeros((self.total_lanes, self.P, self.R_s, self.cfg.d_model), dtype=self.dtype, device=self.device)

        self.st_h_prev = torch.zeros((self.M, self.cfg.d_model), dtype=self.dtype, device=self.device)
        self.st_h_anc = torch.zeros((self.M, self.cfg.d_model), dtype=self.dtype, device=self.device)
        self.st_lanes = torch.full((self.M,), self.scratch_lane, dtype=torch.int64, device=self.device)
        self.st_depths = torch.zeros((self.M,), dtype=torch.int64, device=self.device)
        self.st_positions = torch.zeros((self.M,), dtype=torch.int64, device=self.device)
        self.st_kv_slots = torch.zeros((self.M,), dtype=torch.int32, device=self.device)
        self.st_positions_i32 = torch.zeros((self.M,), dtype=torch.int32, device=self.device)

        self.st_core_out = torch.zeros((self.M, self.cfg.d_model), dtype=self.dtype, device=self.device)
        self.st_logits_out = torch.zeros((self.M, self.cfg.vocab_size), dtype=self.dtype, device=self.device)

        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_wire_cut: bool | None = None

    def reset_caches(self) -> None:
        for s in self.s_rings:
            s.zero_()
        for c in self.c_rings:
            c.zero_()
        for kc in self.k_caches:
            kc.zero_()
        for vc in self.v_caches:
            vc.zero_()
        self.h0_ring.zero_()
        self.h_vert_ring.zero_()

    def _run_m_cell_step_body(self, wire_cut: bool) -> None:
        eff_wc = wire_cut or (self.cfg.variant == "1d_loop")
        assert self.model.anchor_entry is not None
        s_prev = torch.where((self.st_depths == 0).unsqueeze(-1), torch.zeros_like(self.st_h_prev), self.st_h_prev)
        u_in, u_anc = self.model.anchor_entry.prepare_input(s_prev, self.st_h_anc)
        h = u_in
        for idx, blk in enumerate(self.model.core):
            h_in = blk.norm1_pre(h)
            if blk.mixer_kind == "deltanet":
                d_idx = self.delta_layer_map[idx]
                assert isinstance(blk.mixer, GatedDeltaNet2DLayer)
                m_out = blk.mixer.forward_step_ring(
                    h_in, self.s_rings[d_idx], self.c_rings[d_idx],
                    self.st_lanes, self.st_depths, self.st_positions, wire_cut=eff_wc,
                )
            else:
                a_idx = self.attn_layer_map[idx]
                assert isinstance(blk.mixer, CausalAttention2DLayer)
                m_out = blk.mixer.forward_step_kv(
                    h_in, self.model.rope, self.k_caches[a_idx], self.v_caches[a_idx],
                    self.st_kv_slots, self.st_positions_i32,
                )
            h = h + blk.norm1_post(m_out) * blk.ls1.to(h.dtype)
            f_out = blk.ffn(blk.norm2_pre(h))
            h = h + blk.norm2_post(f_out) * blk.ls2.to(h.dtype)

        s_new = self.model.anchor_entry.update_state(s_prev, u_anc, h)
        self.st_core_out.copy_(s_new)
        y_read = self.model.readout(s_new)
        self.st_logits_out.copy_(self.model.lm_head(y_read))

    def _ensure_cuda_graph(self, wire_cut: bool) -> None:
        if not self.use_cuda_graph:
            return
        if self._graph is not None and self._graph_wire_cut == wire_cut:
            return
        self.st_lanes.fill_(self.scratch_lane)
        self.st_depths.zero_()
        self.st_positions.zero_()
        self.st_positions_i32.zero_()
        self.st_kv_slots.fill_(self.scratch_lane * self.P)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                self._run_m_cell_step_body(wire_cut=wire_cut)
        torch.cuda.current_stream(device=self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s), torch.no_grad():
            self._run_m_cell_step_body(wire_cut=wire_cut)
        torch.cuda.current_stream(device=self.device).wait_stream(s)
        self._graph = g
        self._graph_wire_cut = wire_cut
        self.reset_caches()

    def _exec_m_cells(self, wire_cut: bool) -> None:
        if self.use_cuda_graph:
            assert self._graph is not None
            self._graph.replay()
        else:
            self._run_m_cell_step_body(wire_cut=wire_cut)

    @torch.no_grad()
    def _prefill_prompt(self, prompt_ids: list[int], wire_cut: bool, temperature: float, rng: torch.Generator | None) -> int:
        t0_len = len(prompt_ids)
        assert t0_len >= 1
        p_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        h0_all = self.model.prelude(self.model.embed(p_tensor))

        last_logits: torch.Tensor | None = None
        for pos in range(t0_len):
            h0_t = h0_all[pos]
            r_slot = pos % self.R_s
            self.h0_ring[0, r_slot] = h0_t
            if self.enable_shadow:
                self.h0_ring[1, r_slot] = h0_t
            h_prev_t = h0_t
            for p_idx in range(self.P):
                self.st_lanes.fill_(self.scratch_lane)
                self.st_depths.zero_()
                self.st_positions.zero_()
                self.st_positions_i32.zero_()
                self.st_kv_slots.fill_(self.scratch_lane * self.P)

                self.st_h_prev[0] = h_prev_t
                self.st_h_anc[0] = h0_t
                self.st_lanes[0] = 0
                self.st_depths[0] = p_idx
                self.st_positions[0] = pos
                self.st_positions_i32[0] = pos
                self.st_kv_slots[0] = p_idx

                if self.enable_shadow:
                    self.st_h_prev[1] = h_prev_t
                    self.st_h_anc[1] = h0_t
                    self.st_lanes[1] = 1
                    self.st_depths[1] = p_idx
                    self.st_positions[1] = pos
                    self.st_positions_i32[1] = pos
                    self.st_kv_slots[1] = self.P + p_idx

                self._exec_m_cells(wire_cut=wire_cut)
                h_prev_t = self.st_core_out[0].clone()
                self.h_vert_ring[0, p_idx, r_slot] = h_prev_t
                if self.enable_shadow:
                    self.h_vert_ring[1, p_idx, r_slot] = h_prev_t
                if pos == t0_len - 1 and p_idx == self.P - 1:
                    last_logits = self.st_logits_out[0].float().clone()

        assert last_logits is not None
        if temperature <= 0.0:
            return int(last_logits.argmax().item())
        return _sample_from_probs(F.softmax(last_logits / temperature, dim=-1), rng)

    @torch.no_grad()
    def decode_sequential_p(
        self, prompt_ids: list[int], max_new_tokens: int, temperature: float = 0.0, wire_cut: bool = False, seed: int = 42,
    ) -> WavefrontStats:
        self._ensure_cuda_graph(wire_cut=wire_cut)
        self.reset_caches()
        rng = torch.Generator(device=self.device).manual_seed(seed) if temperature > 0.0 else None

        first_tok = self._prefill_prompt(prompt_ids, wire_cut=wire_cut, temperature=temperature, rng=rng)
        gen_tokens: list[int] = [first_tok]
        if max_new_tokens <= 1:
            return WavefrontStats(gen_tokens[:max_new_tokens], len(gen_tokens[:max_new_tokens]), 0, 0, 0, 0, 0.0)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()
        ticks = 0
        t0_len = len(prompt_ids)

        for step_i in range(max_new_tokens - 1):
            pos = t0_len + step_i
            tok_id = torch.tensor([gen_tokens[-1]], dtype=torch.long, device=self.device)
            h0_t = self.model.prelude(self.model.embed(tok_id))[0]
            h_prev_t = h0_t

            for p_idx in range(self.P):
                self.st_lanes.fill_(self.scratch_lane)
                self.st_depths.zero_()
                self.st_positions.zero_()
                self.st_positions_i32.zero_()
                self.st_kv_slots.fill_(self.scratch_lane * self.P)

                self.st_h_prev[0] = h_prev_t
                self.st_h_anc[0] = h0_t
                self.st_lanes[0] = 0
                self.st_depths[0] = p_idx
                self.st_positions[0] = pos
                self.st_positions_i32[0] = pos
                self.st_kv_slots[0] = p_idx

                self._exec_m_cells(wire_cut=wire_cut)
                ticks += 1
                h_prev_t = self.st_core_out[0].clone()

            lg = self.st_logits_out[0].float()
            nxt = int(lg.argmax().item()) if temperature <= 0.0 else _sample_from_probs(F.softmax(lg / temperature, dim=-1), rng)
            gen_tokens.append(nxt)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - t_start
        return WavefrontStats(gen_tokens, len(gen_tokens) - 1, ticks, 0, 0, len(gen_tokens) - 1, wall)

    def _copy_committed_pos_lane0_to_lane1(self, pos: int) -> None:
        if not self.enable_shadow:
            return
        r_s = pos % self.R_s
        r_c = pos % self.R_c
        self.h0_ring[1, r_s].copy_(self.h0_ring[0, r_s])
        self.h_vert_ring[1, :, r_s].copy_(self.h_vert_ring[0, :, r_s])
        for d_i in range(self.n_delta):
            self.s_rings[d_i][1, :, r_s].copy_(self.s_rings[d_i][0, :, r_s])
            self.c_rings[d_i][1, :, r_c].copy_(self.c_rings[d_i][0, :, r_c])
        for a_i in range(self.n_attn):
            self.k_caches[a_i][self.P : 2 * self.P, pos].copy_(self.k_caches[a_i][0 : self.P, pos])
            self.v_caches[a_i][self.P : 2 * self.P, pos].copy_(self.v_caches[a_i][0 : self.P, pos])

    def _promote_shadow_pos_to_lane0(self, pos: int, max_depth_done: int) -> None:
        r_s = pos % self.R_s
        r_c = pos % self.R_c
        self.h0_ring[0, r_s].copy_(self.h0_ring[1, r_s])
        self.h_vert_ring[0, :max_depth_done, r_s].copy_(self.h_vert_ring[1, :max_depth_done, r_s])
        for d_i in range(self.n_delta):
            self.s_rings[d_i][0, :max_depth_done, r_s].copy_(self.s_rings[d_i][1, :max_depth_done, r_s])
            self.c_rings[d_i][0, :max_depth_done, r_c].copy_(self.c_rings[d_i][1, :max_depth_done, r_c])
        for a_i in range(self.n_attn):
            for p_i in range(max_depth_done):
                self.k_caches[a_i][p_i, pos].copy_(self.k_caches[a_i][self.P + p_i, pos])
                self.v_caches[a_i][p_i, pos].copy_(self.v_caches[a_i][self.P + p_i, pos])

    @torch.no_grad()
    def decode_anti_diagonal_wavefront(
        self, prompt_ids: list[int], max_new_tokens: int, temperature: float = 0.0, wire_cut: bool = False, seed: int = 42,
    ) -> WavefrontStats:
        self._ensure_cuda_graph(wire_cut=wire_cut)
        self.reset_caches()
        rng = torch.Generator(device=self.device).manual_seed(seed) if temperature > 0.0 else None

        first_tok = self._prefill_prompt(prompt_ids, wire_cut=wire_cut, temperature=temperature, rng=rng)
        committed: list[int] = [first_tok]
        if max_new_tokens <= 1:
            return WavefrontStats(committed[:max_new_tokens], len(committed[:max_new_tokens]), 0, 0, 0, 0, 0.0)

        t0_len = len(prompt_ids)
        seq_buf: dict[int, int] = {t0_len: first_tok}
        q1_probs_buf: dict[int, torch.Tensor] = {}
        q2_res_probs_buf: dict[int, torch.Tensor] = {}
        shadow_tok_buf: dict[int, int] = {}
        shadow_depth_done: dict[int, int] = {}

        c = t0_len
        fill_k = 1
        init_t = torch.tensor([first_tok], dtype=torch.long, device=self.device)
        h0_init = self.model.prelude(self.model.embed(init_t))[0]
        self.h0_ring[0, c % self.R_s] = h0_init
        if self.enable_shadow:
            self.h0_ring[1, c % self.R_s] = h0_init

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        ticks = 0
        acc_prim = 0
        acc_shad = 0
        rej_full = 0

        while len(committed) < max_new_tokens:
            self.st_lanes.fill_(self.scratch_lane)
            self.st_depths.zero_()
            self.st_positions.zero_()
            self.st_positions_i32.zero_()
            self.st_kv_slots.fill_(self.scratch_lane * self.P)

            active_primary: list[tuple[int, int, int]] = []
            for j in range(fill_k):
                pos_j = c + j
                p_j = (fill_k - 1) - j
                r_j = pos_j % self.R_s
                h_anc_j = self.h0_ring[0, r_j]
                h_prev_j = h_anc_j if p_j == 0 else self.h_vert_ring[0, p_j - 1, r_j]

                self.st_h_prev[j] = h_prev_j
                self.st_h_anc[j] = h_anc_j
                self.st_lanes[j] = 0
                self.st_depths[j] = p_j
                self.st_positions[j] = pos_j
                self.st_positions_i32[j] = pos_j
                self.st_kv_slots[j] = p_j
                active_primary.append((j, pos_j, p_j))

            shadow_row = -1
            sh_pos = c + 1
            sh_p = -1
            if self.enable_shadow and (sh_pos in shadow_tok_buf):
                d_done = shadow_depth_done.get(sh_pos, 0)
                if d_done < self.P - 1:
                    shadow_row = self.P
                    sh_p = d_done
                    r_sh = sh_pos % self.R_s
                    h_anc_sh = self.h0_ring[1, r_sh]
                    h_prev_sh = h_anc_sh if sh_p == 0 else self.h_vert_ring[1, sh_p - 1, r_sh]
                    self.st_h_prev[shadow_row] = h_prev_sh
                    self.st_h_anc[shadow_row] = h_anc_sh
                    self.st_lanes[shadow_row] = 1
                    self.st_depths[shadow_row] = sh_p
                    self.st_positions[shadow_row] = sh_pos
                    self.st_positions_i32[shadow_row] = sh_pos
                    self.st_kv_slots[shadow_row] = self.P + sh_p

            self._exec_m_cells(wire_cut=wire_cut)
            ticks += 1

            verify_logits: torch.Tensor | None = None
            draft_p0_row = -1
            draft_p0_pos = -1
            p1_check_row = -1

            for row_i, pos_i, p_i in active_primary:
                self.h_vert_ring[0, p_i, pos_i % self.R_s] = self.st_core_out[row_i]
                if pos_i == c and p_i == self.P - 1:
                    verify_logits = self.st_logits_out[row_i].float()
                if p_i == 0:
                    draft_p0_row = row_i
                    draft_p0_pos = pos_i
                if p_i == 1 and pos_i == c:
                    p1_check_row = row_i

            if shadow_row >= 0:
                self.h_vert_ring[1, sh_p, sh_pos % self.R_s] = self.st_core_out[shadow_row]
                shadow_depth_done[sh_pos] = sh_p + 1

            new_tokens_to_embed: list[tuple[int, int, int]] = []
            if draft_p0_row >= 0:
                lg0 = self.st_logits_out[draft_p0_row].float()
                nxt_pos = draft_p0_pos + 1
                if nxt_pos < self.max_seq_len:
                    if temperature <= 0.0:
                        d_tok = int(lg0.argmax().item())
                    else:
                        p1_dist = F.softmax(lg0 / temperature, dim=-1)
                        q1_probs_buf[draft_p0_pos] = p1_dist
                        d_tok = _sample_from_probs(p1_dist, rng)
                    seq_buf[nxt_pos] = d_tok
                    new_tokens_to_embed.append((0, nxt_pos, d_tok))

            if self.enable_shadow and p1_check_row >= 0 and ((c + 1) not in shadow_tok_buf) and (c + 1 < self.max_seq_len):
                lg1 = self.st_logits_out[p1_check_row].float()
                prim_draft = seq_buf[c + 1]
                if temperature <= 0.0:
                    cand2 = int(lg1.argmax().item())
                    if cand2 != prim_draft:
                        shadow_tok_buf[c + 1] = cand2
                        shadow_depth_done[c + 1] = 0
                        new_tokens_to_embed.append((1, c + 1, cand2))
                else:
                    p2_dist = F.softmax(lg1 / temperature, dim=-1)
                    p1_dist_c = q1_probs_buf[c]
                    res_q2 = (p2_dist - p1_dist_c).clamp(min=0.0)
                    res_mass = float(res_q2.sum().item())
                    if res_mass > 0.08:
                        q2_norm = res_q2 / res_mass
                        q2_res_probs_buf[c] = q2_norm
                        cand2 = _sample_from_probs(q2_norm, rng)
                        shadow_tok_buf[c + 1] = cand2
                        shadow_depth_done[c + 1] = 0
                        new_tokens_to_embed.append((1, c + 1, cand2))

            if new_tokens_to_embed:
                t_ids = torch.tensor([x[2] for x in new_tokens_to_embed], dtype=torch.long, device=self.device)
                h0_batch = self.model.prelude(self.model.embed(t_ids))
                for idx_e, (ln_e, pos_e, _) in enumerate(new_tokens_to_embed):
                    self.h0_ring[ln_e, pos_e % self.R_s] = h0_batch[idx_e]

            if verify_logits is None:
                fill_k += 1
                continue

            prim_cand = seq_buf[c + 1]
            if temperature <= 0.0:
                target_tok = int(verify_logits.argmax().item())
                if target_tok == prim_cand:
                    acc_prim += 1
                    committed.append(target_tok)
                    self._copy_committed_pos_lane0_to_lane1(c)
                    shadow_tok_buf.pop(c + 1, None)
                    shadow_depth_done.pop(c + 1, None)
                    c += 1
                    fill_k = min(self.P, self.max_seq_len - c)
                elif self.enable_shadow and shadow_tok_buf.get(c + 1) == target_tok and shadow_depth_done.get(c + 1, 0) >= 1:
                    acc_shad += 1
                    committed.append(target_tok)
                    self._copy_committed_pos_lane0_to_lane1(c)
                    d_done = shadow_depth_done[c + 1]
                    self._promote_shadow_pos_to_lane0(c + 1, d_done)
                    seq_buf[c + 1] = target_tok
                    shadow_tok_buf.clear()
                    shadow_depth_done.clear()
                    c += 1
                    fill_k = d_done + 1
                else:
                    rej_full += 1
                    committed.append(target_tok)
                    self._copy_committed_pos_lane0_to_lane1(c)
                    seq_buf[c + 1] = target_tok
                    t_corr = torch.tensor([target_tok], dtype=torch.long, device=self.device)
                    h0_corr = self.model.prelude(self.model.embed(t_corr))[0]
                    self.h0_ring[0, (c + 1) % self.R_s] = h0_corr
                    if self.enable_shadow:
                        self.h0_ring[1, (c + 1) % self.R_s] = h0_corr
                    shadow_tok_buf.clear()
                    shadow_depth_done.clear()
                    c += 1
                    fill_k = 1
            else:
                p_target = F.softmax(verify_logits / temperature, dim=-1)
                q1 = q1_probs_buf.pop(c)
                r1 = float(torch.rand((), device=self.device, generator=rng).item())
                accept_p1 = min(1.0, float(p_target[prim_cand].item()) / max(1e-12, float(q1[prim_cand].item())))

                if r1 < accept_p1:
                    acc_prim += 1
                    committed.append(prim_cand)
                    self._copy_committed_pos_lane0_to_lane1(c)
                    shadow_tok_buf.pop(c + 1, None)
                    shadow_depth_done.pop(c + 1, None)
                    q2_res_probs_buf.pop(c, None)
                    c += 1
                    fill_k = min(self.P, self.max_seq_len - c)
                else:
                    res1_unnorm = (p_target - q1).clamp(min=0.0)
                    p_res1 = res1_unnorm / max(1e-12, float(res1_unnorm.sum().item()))
                    rescued = False
                    if self.enable_shadow and (c + 1 in shadow_tok_buf) and (c in q2_res_probs_buf):
                        sh_cand = shadow_tok_buf[c + 1]
                        q2_s = q2_res_probs_buf.pop(c)
                        d_done = shadow_depth_done.get(c + 1, 0)
                        r2 = float(torch.rand((), device=self.device, generator=rng).item())
                        accept_p2 = min(1.0, float(p_res1[sh_cand].item()) / max(1e-12, float(q2_s[sh_cand].item())))
                        if d_done >= 1 and r2 < accept_p2:
                            rescued = True
                            acc_shad += 1
                            committed.append(sh_cand)
                            self._copy_committed_pos_lane0_to_lane1(c)
                            self._promote_shadow_pos_to_lane0(c + 1, d_done)
                            seq_buf[c + 1] = sh_cand
                            shadow_tok_buf.clear()
                            shadow_depth_done.clear()
                            c += 1
                            fill_k = d_done + 1
                        else:
                            res2_unnorm = (p_res1 - q2_s).clamp(min=0.0)
                            p_res_final = res2_unnorm / max(1e-12, float(res2_unnorm.sum().item()))
                    else:
                        q2_res_probs_buf.pop(c, None)
                        p_res_final = p_res1

                    if not rescued:
                        rej_full += 1
                        sampled_tok = _sample_from_probs(p_res_final, rng)
                        committed.append(sampled_tok)
                        self._copy_committed_pos_lane0_to_lane1(c)
                        seq_buf[c + 1] = sampled_tok
                        t_corr = torch.tensor([sampled_tok], dtype=torch.long, device=self.device)
                        h0_corr = self.model.prelude(self.model.embed(t_corr))[0]
                        self.h0_ring[0, (c + 1) % self.R_s] = h0_corr
                        if self.enable_shadow:
                            self.h0_ring[1, (c + 1) % self.R_s] = h0_corr
                        shadow_tok_buf.clear()
                        shadow_depth_done.clear()
                        c += 1
                        fill_k = 1

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall = time.perf_counter() - t_start
        return WavefrontStats(committed[:max_new_tokens], len(committed[:max_new_tokens]) - 1, ticks, acc_prim, acc_shad, rej_full, wall)
