"""Check the image's Inkling 2 code for Hopper on one H100, with no model and no training.

    python inkling2_hopper.py

The SGLang patch (frameworks/miles/image/sglang.lock.json) adds code for H100s, where the experts run on
Marlin's kernels. Each check compares that code with what it must equal:

- expert LoRA on the Marlin path: the routed LoRA kernels, in source order, give the sorted order's
  deltas bit for bit, and match the torch reference;
- online expert updates: an update repacks into Marlin's existing buffers, at the same addresses that
  captured CUDA graphs hold, byte for byte what a fresh repack gives.

Exits 0 when every check passes.
"""
from __future__ import annotations

import argparse
import sys

import torch
from torch import nn

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def routing(tokens: int, experts: int, top_k: int, g: torch.Generator):
    """dst2src, src2dst and offsets of an EP=1 rank: rows sorted by expert, one per (token, choice)."""
    choices = torch.stack([torch.randperm(experts, generator=g)[:top_k] for _ in range(tokens)])
    flat = choices.flatten()
    dst2src = torch.argsort(flat * (tokens * top_k) + torch.arange(tokens * top_k)).int()
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(flat, minlength=experts).cumsum(0)]).int()
    src2dst = torch.empty_like(dst2src)
    src2dst[dst2src.long()] = torch.arange(dst2src.numel(), dtype=torch.int32)
    return dst2src, src2dst, offsets


def lora_kernels(nvfp4: bool, tokens: int = 37) -> None:
    from sglang.kernels.ops.lora.moe import inkling2_routed
    from sglang.test.kernels import inkling2_lora_reference as ref

    experts, top_k, n, rank = 128, 8, 1152, 16   # Inkling 2 Mini's expert widths
    g = torch.Generator().manual_seed(7 + nvfp4)
    dst2src, src2dst, offsets = routing(tokens, experts, top_k, g)
    rows, order = dst2src.numel(), dst2src.long()
    h = torch.randn(tokens, 2 * rank, generator=g).bfloat16()
    b = (torch.randn(experts, 2 * n, rank, generator=g) * 0.1).bfloat16()
    a = (torch.randn(experts, rank, n, generator=g) * 0.05).bfloat16()
    acc_src = torch.randn(rows, 2 * n, generator=g).to(torch.float32 if nvfp4 else torch.bfloat16)
    gammas = torch.rand(rows, generator=g)
    mask = (torch.rand(tokens, generator=g) > 0.2).float()
    token_amax = torch.rand(tokens, generator=g) * 4 + 0.5
    w_amax, denominator = torch.rand(experts, generator=g) * 0.2 + 0.01, torch.tensor([6.0])
    caps = dict(gate_cap=4.0, up_cap=25.0)

    def run(module, device, source):
        to = lambda t: t.to(device)  # noqa: E731
        scales = None
        if nvfp4:
            amax = token_amax if source else token_amax[order // top_k]
            scales = (to(amax), to(w_amax), to(denominator))
        acc = to((acc_src if source else acc_src[order]).clone())
        kwargs = {"source_order": True} if source else {}
        module.routed_gate_up_delta(h=to(h), b=to(b), acc=acc, dst2src=to(dst2src), offsets=to(offsets), top_k=top_k,
                                    global_experts=experts, nvfp4_scales=scales, **kwargs)
        down = {"dst2src": to(dst2src), "top_k": top_k} if source else {}
        inner = module.routed_down_inner(acc=acc, gammas=to(gammas if source else gammas[order]), a=to(a),
                                         offsets=to(offsets), global_experts=experts, nvfp4_scales=scales,
                                         **caps, **down)
        ranks = module.routed_token_rank(inner=inner, src2dst=to(src2dst), offsets=to(offsets), mask=to(mask),
                                         top_k=top_k)
        return acc.cpu(), inner.cpu(), ranks.cpu()

    name = "nvfp4" if nvfp4 else "bf16"
    acc_s, inner_s, ranks_s = run(inkling2_routed, "cuda", source=False)
    acc_m, inner_m, ranks_m = run(inkling2_routed, "cuda", source=True)
    check(f"LoRA kernels ({name}): source order lands the sorted order's deltas",
          torch.equal(acc_m[order], acc_s) and torch.equal(inner_m[:rows], inner_s[:rows])
          and torch.equal(ranks_m, ranks_s))
    _, _, ranks_r = run(ref, "cpu", source=True)
    rel = ((ranks_m - ranks_r).norm() / ranks_r.norm().clamp_min(1e-30)).item()
    check(f"LoRA kernels ({name}): source order matches the torch reference", rel < 1e-2, f"relative error {rel:.2e}")


def marlin_reload(fmt: str) -> None:
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts

    experts, rows, width = 2, 512, 256
    nvfp4 = fmt == "nvfp4"
    repack = marlin_sm90.repack if nvfp4 else marlin_sm90.repack_mxfp8

    def tensors(seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        if nvfp4:
            weight = torch.randint(0, 256, (experts, rows, width // 2), dtype=torch.uint8, device="cuda", generator=g)
            scale = (torch.rand(experts, rows, width // 16, device="cuda", generator=g) * 4 + 0.25)
            return weight, scale.to(torch.float8_e4m3fn)
        weight = torch.randn(experts, rows, width, device="cuda", generator=g).to(torch.float8_e4m3fn)
        scale = torch.randint(120, 130, (experts, rows, width // 32), dtype=torch.uint8, device="cuda", generator=g)
        return weight, scale

    layer = Inkling2Experts.__new__(Inkling2Experts)
    nn.Module.__init__(layer)
    first, update = tensors(1), tensors(2)
    layer.register_parameter("w13_weight", nn.Parameter(first[0].clone(), requires_grad=False))
    layer.register_parameter("w13_scale", nn.Parameter(first[1].clone(), requires_grad=False))
    layer.ep_size, layer.ep_rank, layer.tp_size, layer.tp_rank = 1, 0, 1, 0
    layer.hip, layer.native_sm120, layer.use_marlin = False, False, True
    layer._nvfp4_scale_shapes = {"w13": tuple(first[1].shape)} if nvfp4 else {}
    layer._marlin, layer._marlin_specs, layer._marlin_staging, layer._identity = {}, {}, {}, None
    # the first load's repack, as swizzle_nvfp4_scales does it (w2 omitted: the same code)
    layer._marlin["w13"] = repack(layer.w13_weight.data, layer.w13_scale.data)
    layer._marlin_specs["w13"] = {"weight": (tuple(first[0].shape), first[0].dtype),
                                  "scale": (tuple(first[1].shape), first[1].dtype)}
    layer.w13_weight.data = layer.w13_weight.data.new_empty((experts, 0, 0))
    layer.w13_scale.data = layer.w13_scale.data.new_empty((experts, 0, 0))
    pointers = [t.data_ptr() for t in layer._marlin["w13"] if isinstance(t, torch.Tensor)]
    # an online update: the loader stages each tensor, the post-load hook repacks the pair in place
    layer._load_shard(layer.w13_weight, update[0], dim=2)
    layer._load_shard(layer.w13_scale, update[1], dim=2,
                      checkpoint_shape=tuple(first[1].shape) if nvfp4 else None)
    layer.swizzle_nvfp4_scales()
    fresh = repack(update[0], update[1])
    same = all(torch.equal(mine, theirs) for mine, theirs in zip(layer._marlin["w13"], fresh)
               if isinstance(mine, torch.Tensor))
    check(f"Marlin reload ({fmt}): an update repacks into the same buffers, as a fresh repack",
          same and pointers == [t.data_ptr() for t in layer._marlin["w13"] if isinstance(t, torch.Tensor)]
          and not layer._marlin_staging)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        print("FAIL: this check needs one Hopper (SM90) GPU", flush=True)
        return 1
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    for nvfp4 in (True, False):
        lora_kernels(nvfp4)
    for fmt in ("nvfp4", "mxfp8"):
        marlin_reload(fmt)
    print(f"{'all checks passed' if not FAILURES else f'{len(FAILURES)} failed: ' + '; '.join(FAILURES)}", flush=True)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
