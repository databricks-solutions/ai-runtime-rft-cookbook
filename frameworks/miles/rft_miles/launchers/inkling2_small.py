# Copyright 2025-2026 RadixArk, Inc. Modified for the RFT cookbook (see THIRD_PARTY_NOTICES.md).
# Licensed under the Apache License, Version 2.0 (see LICENSE-APACHE at the repository root).
# Derived from miles' scripts/run_inkling2.py at c6cf9c9 (rft_miles/miles.lock.json).
"""Inkling 2 Small on miles: LoRA on H100 nodes, with upstream's recipe for the model (miles'
docs/models/thinkingmachines/inkling-2-small.md).

It takes the options and `--extra-args` of upstream's GLM-5.3-Flash launcher, which rft_miles.render drives
the same way, plus the LoRA rank and alpha. Unlike upstream's Inkling 2 launcher, it is one command, takes
its paths as options, loads the frozen base as the reference checkpoint so a resumed adapter restores its
optimizer state, and offloads the trainer's base to node-local disk. The trainer's BF16 base needs 32 GPUs,
so each GPU holds 12 experts of each layer. A multi-turn recipe splits each trajectory over GPUs (context
parallelism): with a whole trajectory on each GPU, the GPU holding the most-routed experts runs out of memory.
The engines keep the release's quantized base and add the BF16 adapters.
"""
import os
from dataclasses import dataclass

import typer

from miles.utils.external_utils import command_utils as U

from rft_miles.nccl import network_env

MEGATRON_MODEL_TYPE = "inkling2"


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    model_name: str = "Inkling2"
    num_nodes: int = 1
    num_gpus_per_node: int = 8
    run_id: str = U.create_run_id()
    hf_checkpoint: str = "/root/models/Inkling2"
    ckpt_dir: str = "/root/models"               # holds <MEGATRON_MODEL_TYPE>_torch_dist
    megatron_path: str = "/root/Megatron-LM"
    train_offload_dir: str = "/root/train_offload"   # node-local: the trainer's BF16 base while the engines run
    num_rollout: int = 2
    rollout_max_response_len: int = 4096
    sglang_context_length: int = 8192
    lora_rank: int = 0                           # required: the full-size model trains LoRA only
    lora_alpha: int = 32
    sglang_mem_fraction_static: float = 0.85     # H100: the experts fill most of an engine GPU
    max_tokens_per_gpu: int = 6144               # H100: 201k-vocab fp32 logits beside 12 experts a layer
    extra_args: str = ""


def parallel_args(args: ScriptArgs) -> str:
    """The trainer's layout, which the HF -> torch_dist conversion uses too (rft_miles.launch, stage_model)."""
    return (
        "--tensor-model-parallel-size 1 "
        "--pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 "
        f"--expert-model-parallel-size {args.num_nodes * args.num_gpus_per_node} "
        "--expert-tensor-parallel-size 1 "
    )


def train_args(args: ScriptArgs) -> str:
    if args.lora_rank <= 0:
        raise SystemExit("Inkling 2 Small trains LoRA only: set the recipe's train.lora_rank")
    gpus = args.num_gpus_per_node
    ckpt_args = (
        f"--hf-checkpoint {args.hf_checkpoint} "
        f"--ref-load {args.ckpt_dir}/{MEGATRON_MODEL_TYPE}_torch_dist "
        "--megatron-to-hf-mode raw "
    )
    rollout_args = (
        "--apply-chat-template "
        "--rollout-shuffle "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        "--rollout-temperature 1 "
        "--balance-data "
    )
    algorithm_args = (
        "--advantage-estimator grpo "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--use-tis "
        "--use-rollout-routing-replay "
    )
    optimizer_args = (
        "--optimizer adam "
        "--lr 5e-5 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        "--use-distributed-optimizer "
        "--accumulate-allreduce-grads-in-fp32 "
    )
    perf_args = (
        f"{parallel_args(args)}"
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {args.max_tokens_per_gpu} "
        # the trainer's BF16 base would not fit in host memory beside the engines' quantized base backup
        "--offload-train-target disk "
        f"--offload-train-disk-dir {args.train_offload_dir} "
    )
    lora_args = (
        f"--lora-rank {args.lora_rank} "
        f"--lora-alpha {args.lora_alpha} "
        "--target-modules all-linear "
        "--experts-shared-outer-loras "
        # The engines keep the base they loaded across pauses, so each sync carries the adapters only: a
        # resynced NVFP4 base would come back requantized from the trainer's BF16 copy.
        "--lora-base-cpu-backup "
        "--sglang-lora-backend triton "
        "--sglang-max-loras-per-batch 1 "
        f"--sglang-max-lora-rank {args.lora_rank} "
        "--check-lora-weight-equal "
    )
    sglang_args = (
        f"--rollout-num-gpus-per-engine {gpus} "
        f"--sglang-ep-size {gpus} "
        "--sglang-attention-backend fa4 "
        "--sglang-bf16-gemm-backend torch "
        "--sglang-page-size 128 "
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction_static} "
        f"--sglang-context-length {args.sglang_context_length} "
    )
    misc_args = (
        "--bf16 "
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--no-bias-dropout-fusion "
        "--colocate "
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {gpus} "
        f"--num-gpus-per-node {gpus} "
    )
    return (
        f"{ckpt_args}{rollout_args}{algorithm_args}{optimizer_args}{perf_args}{lora_args}{sglang_args}"
        f"{misc_args}{args.extra_args} "
    )


def execute(args: ScriptArgs) -> None:
    extra_env_vars = {
        "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1",
        # inductor's subprocess compile pool deadlocks under the torch_memory_saver LD_PRELOAD (--colocate)
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    if args.num_nodes > 1:
        # miles starts the trainer with NCCL_CUMEM_ENABLE=0; cross-node NVLink needs NCCL's cuMem buffers
        extra_env_vars["NCCL_CUMEM_ENABLE"] = "1"
    # ray's runtime_env replaces the actor env; without the JIT cache dirs the kernels recompile every run
    for cache_var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        if os.environ.get(cache_var):
            extra_env_vars[cache_var] = os.environ[cache_var]
    extra_env_vars.update(network_env())   # InfiniBand nodes: NCCL's own transport, not the image's EFA plugin
    args.create_backend().execute_train(
        train_args=train_args(args),
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE,
        extra_env_vars=extra_env_vars,
        megatron_path=args.megatron_path,
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
