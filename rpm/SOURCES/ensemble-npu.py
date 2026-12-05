#!/usr/bin/env python3
"""ensemble-npu: local LLM generation service (OpenAI-compatible).

Serves Qwen3-0.6B INT4 on the Intel NPU when available, falling back
to CPU when the NPU driver is broken (2026-12-05: the driver was
updated and both the PLUGIN workaround and the default compiler path
fail — see the NPU blocker note in the report). The service is the
RH-internal local generation option: no cloud, no EnMaaS, zero cost.

Endpoints:
  GET  /health            liveness + device actually in use
  GET  /v1/models         model identity
  POST /v1/chat/completions  OpenAI-compatible generation

Usage: ensemble-npu.py [--port 8795]
Environment: sourced from env.sh equivalents — PYTHONPATH and
LD_LIBRARY_PATH must point at the GenAI/OpenVINO installs under
~/.FlossWare/ai/install/ (the systemd unit handles this).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AI_ROOT = os.environ.get("ENSEMBLE_AI_ROOT",
                         os.path.expanduser("~/.FlossWare/ai"))
MODEL_DIR = os.path.join(
    AI_ROOT, "models/openvino/qwen3-0.6b-int4")
DEFAULT_PORT = 8795
MAX_BODY = 1 << 20  # 1MB
MAX_NEW_TOKENS_CAP = 512

logger = logging.getLogger("ensemble-npu")

_pipe = None
_device = None
# ce-r F1 (critical): the GenAI pipeline is NOT thread-safe — one
# generate() at a time (the NPU serving prototype used a FIFO queue
# for exactly this reason). ThreadingHTTPServer dispatches handlers
# concurrently; the lock serializes the pipeline access.
_pipe_lock = threading.Lock()


def _load_pipeline():
    """Try NPU, fall back to CPU. Sets _device for /health reporting."""
    global _pipe, _device
    sys.path.insert(0, os.path.join(
        AI_ROOT, "install/openvino-genai-2026.5/python"))
    sys.path.insert(0, os.path.join(
        AI_ROOT, "install/openvino-2026.5-python"))
    # library paths for the GenAI native runtime
    for libdir in (
            os.path.join(AI_ROOT,
                         "install/openvino-2026.5-python/openvino/libs"),
            os.path.join(AI_ROOT,
                         "install/openvino-genai-2026.5/runtime/lib/intel64")):
        if os.path.isdir(libdir):
            os.environ["LD_LIBRARY_PATH"] = (
                libdir + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    import openvino_genai as genai
    # NPU attempt: the old workaround (IE_NPU_COMPILER_TYPE=PLUGIN)
    # broke with the 2026-12 driver update (NPU_COMPILER_VERSION
    # unsupported). Try default compiler, then PLUGIN, then CPU.
    for device, env_override in (
            ("NPU", None),
            ("NPU", {"IE_NPU_COMPILER_TYPE": "PLUGIN"}),
            ("CPU", None)):
        saved = {}
        try:
            if env_override:
                saved = {k: os.environ.get(k) for k in env_override}
                os.environ.update(env_override)
            else:
                # clear any stale override from a prior attempt
                os.environ.pop("IE_NPU_COMPILER_TYPE", None)
            pipe = genai.LLMPipeline(MODEL_DIR, device=device)
            _pipe = pipe
            _device = device
            if device != "NPU":
                logger.warning(
                    "NPU unavailable, falling back to %s (driver issue "
                    "or model load failure on prior attempts)", device)
            return
        except Exception as exc:
            logger.info("device=%s override=%s failed: %s",
                        device, bool(env_override), str(exc)[:120])
            continue
        finally:
            # restore the pre-attempt environment (ce-r F4: the old
            # code only restored on the env_override path and could
            # leave a stale value when falling through)
            for k, orig in saved.items():
                if orig is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = orig
    raise RuntimeError(
        "could not load the model on NPU or CPU — check "
        f"{MODEL_DIR} exists and OpenVINO is installed under {AI_ROOT}")


class Handler(BaseHTTPRequestHandler):
    server_version = "EnsembleNPU/1"

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {
                "ok": _pipe is not None,
                "device": _device,
                "model": "qwen3-0.6b-int4",
                "service": "ensemble-npu",
            })
        elif self.path == "/v1/models":
            self._send(200, {
                "object": "list",
                "data": [{"id": "qwen3-0.6b",
                          "object": "model", "owned_by": "local-npu"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY:
            self._send(413, {"error": "request too large"})
            return
        try:
            req = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, ValueError):
            self._send(400, {"error": "invalid JSON"})
            return
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send(400, {"error": "messages required"})
            return
        # flatten to a single prompt (OpenAI-style multi-turn → text)
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(content)
        prompt = "\n".join(parts)
        max_tokens = req.get("max_tokens", 128)
        if not isinstance(max_tokens, int) or max_tokens < 1:
            max_tokens = 128
        max_tokens = min(max_tokens, MAX_NEW_TOKENS_CAP)
        t0 = time.perf_counter()
        try:
            with _pipe_lock:
                text = _pipe.generate(prompt, max_new_tokens=max_tokens,
                                      do_sample=False)
        except Exception as exc:
            self._send(500, {"error": f"generation failed: {exc}"})
            return
        dt = time.perf_counter() - t0
        # rough token count from the output length
        approx_tokens = max(1, len(text.split())
                            if text.strip() else max_tokens)
        self._send(200, {
            "object": "chat.completion",
            "model": req.get("model", "qwen3-0.6b"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": max(1, len(prompt.split())),
                "completion_tokens": approx_tokens,
                "total_tokens": max(1, len(prompt.split())) + approx_tokens,
            },
            "_latency_ms": int(dt * 1000),
            "_device": _device,
        })

    def log_message(self, fmt, *args):
        pass  # keep stdout clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    print("loading model (NPU → CPU fallback)...", flush=True)
    _load_pipeline()
    print(f"ensemble-npu serving on 127.0.0.1:{args.port} "
          f"(device: {_device})", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
