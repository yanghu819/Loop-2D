"""Zero-Dependency OpenAI-Compatible `/v1/chat/completions` Server for `Inkling VarLoop + 2D-AttnRes`.

Supports:
  - Standard OpenAI Python SDK, `curl`, Cursor, and OpenWebUI clients (`stream=True` SSE & `stream=False`).
  - Dynamic per-request VarLoop gear selection WITHOUT reloading weights:
      * `"reasoning_effort": "low" | "medium" | "high"` automatically maps to `P = 1 | 2 | 3`, OR
      * explicit `"loop_passes": 1..5` and `"carry_cut": true|false` in the JSON request body.
  - Optional `--extra /path/to/attnres_2d_extra.pt` to mount a `~10 KB` `2D-AttnRes` cartridge
    directly onto untouched official `TML-d24-varloop` weights.

Usage:
  python -m loop2d.serve --ckpt /path/to/ckpt --mode attnres_2d --port 8000
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import time
import uuid

import torch
from transformers import AutoTokenizer

from loop2d.looped_moe import AttnRes2DLoopedMoE, generate_stream_looped_moe

_EFFORT_TO_PASSES = {"low": 1, "medium": 2, "high": 3}


def extract_clean_delta(prev_text: str, full_text: str) -> tuple[str, str]:
    clean = (
        full_text.replace("<|message_model|>", "")
        .replace("<|content_thinking|>", "<think>\n")
        .replace("<|content_thought|>", "<think>\n")
        .replace("<|content_text|>", "\n</think>\n\n")
        .replace("<|end_message|>", "")
        .replace("<|content_model_end_sampling|>", "")
    )
    return clean[len(prev_text) :], clean


class Loop2DServerState:
    def __init__(self, model: AttnRes2DLoopedMoE, tok: AutoTokenizer, eos_ids: set[int], default_passes: int, device: torch.device):
        self.model = model
        self.tok = tok
        self.eos_ids = eos_ids
        self.default_passes = default_passes
        self.device = device
        self.lock = threading.Lock()
        self.model_id = f"inkling-varloop-{model.mode}"


def make_handler(state: Loop2DServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_id,
                                "object": "model",
                                "owned_by": "loop2d",
                                "added_scalars": state.model.count_added_params(),
                            }
                        ],
                    },
                )
            elif self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "model": state.model_id})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            messages = body.get("messages") or []
            effort = str(body.get("reasoning_effort", "high")).lower()
            loop_passes = int(body.get("loop_passes", _EFFORT_TO_PASSES.get(effort, state.default_passes)))
            carry_cut = bool(body.get("carry_cut", False))
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
            temperature = float(body.get("temperature", 0.6))
            top_p = float(body.get("top_p", 0.95))
            stream = bool(body.get("stream", False))

            rendered = state.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, reasoning_effort=effort if effort in _EFFORT_TO_PASSES else "high"
            )
            prompt_ids = state.tok.encode(rendered, add_special_tokens=False)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            with state.lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    buf_ids: list[int] = []
                    prev_clean = ""
                    last_stats: dict = {}
                    for tid, stats in generate_stream_looped_moe(
                        model=state.model,
                        prompt_ids=prompt_ids,
                        eos_ids=state.eos_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        carry_cut=carry_cut,
                        active_loop_passes=loop_passes,
                        device=state.device,
                    ):
                        last_stats = stats
                        buf_ids.append(tid)
                        delta, prev_clean = extract_clean_delta(prev_clean, state.tok.decode(buf_ids, skip_special_tokens=False))
                        if delta:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": state.model_id,
                                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                    done_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(buf_ids),
                            "total_tokens": len(prompt_ids) + len(buf_ids),
                            "loop2d_telemetry": last_stats,
                        },
                    }
                    self.wfile.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    buf_ids = []
                    last_stats = {}
                    for tid, stats in generate_stream_looped_moe(
                        model=state.model,
                        prompt_ids=prompt_ids,
                        eos_ids=state.eos_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        carry_cut=carry_cut,
                        active_loop_passes=loop_passes,
                        device=state.device,
                    ):
                        buf_ids.append(tid)
                        last_stats = stats
                    _, clean_txt = extract_clean_delta("", state.tok.decode(buf_ids, skip_special_tokens=False))
                    self._send_json(
                        200,
                        {
                            "id": req_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": state.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": clean_txt.strip()},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": len(buf_ids),
                                "total_tokens": len(prompt_ids) + len(buf_ids),
                                "loop2d_telemetry": last_stats,
                            },
                        },
                    )

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="OpenAI-compatible HTTP server for Inkling VarLoop + 2D-AttnRes")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--extra", type=Path, default=None, help="Optional 10KB attnres_2d_extra.pt cartridge")
    p.add_argument("--mode", choices=list(AttnRes2DLoopedMoE.VALID_MODES), default="attnres_2d")
    p.add_argument("--max-loop-passes", type=int, default=3)
    p.add_argument("--default-loop-passes", type=int, default=2)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    tok = AutoTokenizer.from_pretrained(str(args.ckpt))
    eos_ids = {200006, 199999}
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))

    model = AttnRes2DLoopedMoE.from_bf16_dir(
        args.ckpt,
        mode=args.mode,
        loop_num_passes=max(args.max_loop_passes, args.default_loop_passes),
        extra_path=args.extra,
        grad_checkpoint=False,
        attn_backend="eager",
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device=device,
    ).eval()

    state = Loop2DServerState(model, tok, eos_ids, args.default_loop_passes, device)
    srv = HTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[loop2d.serve] Serving {state.model_id} (+{model.count_added_params():,} scalars) "
        f"at http://{args.host}:{args.port}/v1/chat/completions",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
