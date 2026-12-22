"""Start one Inkling 2 SGLang engine on one node of 8 H100s with the flags miles gives its engines, and ask it
for a completion. No trainer, no adapter, no checkpoints.

    python inkling2_serving.py --model <volume root>/models/Inkling-2-Small@<revision>

The flags are TP = EP = 8, LoRA on every linear layer with shared-outer expert adapters, FlashAttention 4 and
CUDA graphs for decode. A training run reaches the engine's start only after copying the model to every node,
so this check runs it on its own: the model is copied to node-local disk first, where the engines read it.

Exits 0 when the engine starts and answers.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PORT = 30000
# miles' --target-modules all-linear for Inkling 2, as its engines receive them
LORA_TARGETS = [
    *(f"model.llm.layers.*.attn.{member}" for member in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")),
    "model.llm.layers.*.mlp.experts.gate_up_proj",
    "model.llm.layers.*.mlp.experts.down_proj",
    "lm_head",
]
STARTUP_S = 2400


def copy_model(source: Path, dest: Path) -> None:
    files = [path for path in source.rglob("*") if path.is_file()]

    def copy(path: Path) -> None:
        out = dest / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists() or out.stat().st_size != path.stat().st_size:
            shutil.copyfile(path, out)

    start = time.time()
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(copy, files))
    size = sum(path.stat().st_size for path in files) / 2**30
    print(f"copied {size:.1f} GiB to {dest} in {time.time() - start:.0f} s", flush=True)


def engine_command(model: Path) -> list[str]:
    """The flags miles' rollout manager gives an Inkling 2 engine in adapter serving (its trainer-side flags,
    the memory saver and the weight backups, left out)."""
    return [
        sys.executable, "-m", "sglang.launch_server", "--trust-remote-code", "--model-path", str(model),
        "--host", "127.0.0.1", "--port", str(PORT), "--random-seed", "43", "--tp-size", "8", "--ep-size", "8",
        "--skip-server-warmup", "--enable-return-routed-experts", "--no-enable-decoder-swa-bounded-replay",
        "--enable-lora", "--max-loras-per-batch", "1", "--max-lora-rank", "32", "--lora-target-modules", *LORA_TARGETS,
        "--context-length", "8192", "--mem-fraction-static", "0.85", "--page-size", "128",
        "--reasoning-parser", "inkling", "--tool-call-parser", "inkling2", "--sampling-defaults", "openai",
        "--attention-backend", "fa4", "--bf16-gemm-backend", "torch", "--cuda-graph-backend-prefill", "disabled",
        "--lora-backend", "triton", "--experts-shared-outer-loras", "--lora-use-virtual-experts",
    ]


def request(path: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        text = response.read().decode()
    return json.loads(text) if text.strip().startswith(("{", "[")) else {"text": text}


def wait_ready(engine: subprocess.Popen) -> float:
    start = time.time()
    while time.time() - start < STARTUP_S:
        if engine.poll() is not None:
            raise SystemExit(f"FAIL engine start: SGLang exited with {engine.returncode}")
        try:
            request("/health", timeout=10)
            return time.time() - start
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(10)
    raise SystemExit(f"FAIL engine start: not ready after {STARTUP_S} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="the staged model (stage_model's) on the volume")
    parser.add_argument("--local-dir", type=Path, default=Path("/local_disk0/inkling2-serving"))
    args = parser.parse_args()
    model = args.local_dir / args.model.name
    copy_model(args.model, model)
    engine = subprocess.Popen(engine_command(model), start_new_session=True)
    try:
        print(f"PASS engine start: ready in {wait_ready(engine):.0f} s", flush=True)
        answer = request("/generate", {"text": "The capital of France is",
                                       "sampling_params": {"max_new_tokens": 24, "temperature": 0}})
        text = answer.get("text", "") if isinstance(answer, dict) else ""
        print(f"{'PASS' if text.strip() else 'FAIL'} generate without an adapter: {text!r}", flush=True)
        return 0 if text.strip() else 1
    finally:
        os.killpg(engine.pid, signal.SIGTERM)
        try:
            engine.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(engine.pid, signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())
