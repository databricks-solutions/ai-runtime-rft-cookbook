"""Check, inside the built image, that it can run upstream miles' paths the cookbook's recipes use.

    python verify_image.py

The image carries miles' dependencies, not miles: the cookbook installs the pinned miles at job
start (frameworks/miles/rft_miles/miles.lock.json). This checks what that miles needs from them:
the SGLang features it asserts on, the models and parsers the recipes serve, and the kernels they
import; that the cookbook's SGLang patch (image/sglang.lock.json) is in, so SGLang serves Inkling 2
Small for miles' LoRA recipes; and what the cookbook's tasks need (OfficeQA's retrieval, judge
credentials and compute sandbox).
"""
from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import importlib.util
import re
import shutil
import sys
from pathlib import Path

# the recipes' --sglang-tool-call-parser and --sglang-reasoning-parser values (recipes/*/miles/*)
TOOL_CALL_PARSERS = ("glm47", "qwen3_coder", "inkling2")
REASONING_PARSERS = ("glm45", "inkling")
# Inkling 2 Small: SGLang's model and the modules miles' Inkling 2 trainer imports from it
INKLING2_MODULES = ("sglang.srt.models.inkling2", "sglang.srt.models.inkling2_vision",
                    "sglang.srt.multimodal.inkling2", "sglang.srt.parser.inkling2.server")
# the kernels Inkling 2's serving on H100 imports only on first use: FA4's Hopper forward, Inkling 2's Hopper
# decode attention, the Marlin expert GEMM and the routed expert-LoRA kernels
INKLING2_H100_KERNELS = ("sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm90",
                         "sglang.kernels.ops.attention.inkling2_decode_attention_sm90",
                         "sglang.kernels.ops.gemm.inkling2_marlin_sm90",
                         "sglang.kernels.ops.lora.moe.inkling2_routed")
SGLANG_PYPROJECT = Path("/sgl-workspace/sglang/python/pyproject.toml")


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:   # a parent package is missing too
        return False


def fields(record) -> set[str]:
    if dataclasses.is_dataclass(record):
        return {f.name for f in dataclasses.fields(record)}
    import msgspec

    return {f.name for f in msgspec.structs.fields(record)}


def inkling2_problems() -> list[str]:
    """What miles' Inkling 2 LoRA recipes need from the patched SGLang."""
    missing = [name for name in INKLING2_MODULES if not has_module(name)]
    if missing:
        return [f"SGLang serves no Inkling 2 Small (no {', '.join(missing)}): the SGLang patch is not in"]
    problems = []
    try:
        from sglang.srt.lora.layers import shared_outer_expert_layer_types
        from sglang.srt.lora.utils import LORA_FUSED_MEMBERS
        from sglang.srt.models.inkling_common import attn as inkling_attn
        from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts, Inkling2MoE

        importlib.import_module("sglang.srt.models.inkling2")   # registers its expert LoRA
        # the model imports without CuTe DSL (SGLang catches the error), but its FA4 attention needs it
        cute_error = inkling_attn._cute_import_error
        if cute_error is not None:
            problems.append(f"Inkling 2's FA4 attention: CuTe DSL fails to import ({cute_error!r})")
        if LORA_FUSED_MEMBERS["qkvr"][4:] != ("gate_attn", "attn_sink_proj"):
            problems.append("SGLang's LoRA loads Inkling's four qkvr members, not Inkling 2's six")
        if Inkling2Experts not in shared_outer_expert_layer_types():
            problems.append("SGLang registers no LoRA wrapper for Inkling 2's experts")
        if not hasattr(Inkling2MoE, "_capture_routed_experts"):
            problems.append("Inkling 2's MoE records no routed experts: rollout routing replay needs them")
    except Exception as error:  # noqa: BLE001
        problems.append(f"Inkling 2 LoRA: {type(error).__name__}: {error}")
    for name in INKLING2_H100_KERNELS:
        try:
            importlib.import_module(name)
        except Exception as error:  # noqa: BLE001
            problems.append(f"import {name}: {type(error).__name__}: {error}")
    pin = re.search(r'"tml-renderers==([^ ;"]+)', SGLANG_PYPROJECT.read_text())
    installed = importlib.metadata.version("tml-renderers")
    if pin and installed != pin.group(1):
        problems.append(f"tml-renderers {installed} is installed; SGLang pins {pin.group(1)}")
    return problems


def main() -> int:
    problems = []
    for name in ("torch", "sglang", "megatron.core", "transformer_engine", "flash_attn", "flash_attn.cute", "fla",
                 "tilelang", "deep_gemm", "ray", "transformers", "typer", "huggingface_hub", "omegaconf",
                 "sglang.srt.models.glm5_next", "radix_transfer_plugins.stashes.token_output", "mooncake.store",
                 "bm25s", "databricks.sdk.core", "openai", "sympy", "pylatexenc", "datasets"):
        try:
            importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 - report every missing piece at once
            problems.append(f"import {name}: {type(error).__name__}: {error}")
    try:
        from sglang.srt.arg_groups.fields.parallel import Parallel

        if "gated_launch_port" not in fields(Parallel):
            problems.append("SGLang serves no launch gate (Parallel.gated_launch_port): miles waits for it")
    except Exception as error:  # noqa: BLE001
        problems.append(f"sglang Parallel arguments: {type(error).__name__}: {error}")
    try:
        from sglang.srt.function_call.function_call_parser import FunctionCallParser
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        problems += [f"SGLang has no tool-call parser {p!r}" for p in TOOL_CALL_PARSERS
                     if p not in FunctionCallParser.ToolCallParserEnum]
        problems += [f"SGLang has no reasoning parser {p!r}" for p in REASONING_PARSERS
                     if p not in ReasoningParser.DetectorMap]
    except Exception as error:  # noqa: BLE001
        problems.append(f"sglang parsers: {type(error).__name__}: {error}")
    problems += inkling2_problems()
    for name in ("miles", "miles_dashboard", "miles_gpu_delta"):
        if has_module(name):
            problems.append(f"the image carries {name}; the cookbook installs the pinned miles at job start")
    for tool in ("nvcc", "ninja", "ray", "torchrun"):
        if not shutil.which(tool):
            problems.append(f"{tool} is not on PATH (JIT kernels and the launcher need it)")
    if not shutil.which("bwrap"):
        problems.append("bwrap is not on PATH (the strict compute sandbox needs it)")
    import torch

    print(f"torch {torch.__version__} (CUDA {torch.version.cuda})")
    import sglang

    print(f"sglang {getattr(sglang, '__version__', '?')} at {sglang.__file__}")
    for problem in problems:
        print(f"PROBLEM: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
