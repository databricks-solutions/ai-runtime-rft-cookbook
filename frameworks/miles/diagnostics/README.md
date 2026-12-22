# Check SGLang shutdown

Use this probe to test one SGLang server without running training or Ray. It requires the miles
image and a small model already staged on your volume, such as the math recipe's Qwen3.5-2B.
Each job uses one H100, has a 30-minute limit, and does not change checkpoints.

From the repository root, with your workspace settings in `site.env`:

```bash
source site.env
databricks air run -f frameworks/miles/diagnostics/sglang_stop.yaml -p "$RFT_PROFILE" \
  --override environment.unity_catalog_image="$RFT_MILES_IMAGE" \
  --override env_variables.MODE=clean \
  --override env_variables.MODEL="$RFT_VOLUME_ROOT/models/Qwen3.5-2B@15852e8c1636"
```

Start with `clean`, then change `MODE` to compare shutdown paths:

| Mode | Signal target | Diagnostics |
|---|---|---|
| `clean` | Server process | Default settings |
| `crash` | Detokenizer | Default settings |
| `nodiag` | Detokenizer | Python stack and CUDA dump diagnostics disabled |
| `group` | Server's process group | Default settings; closer to miles' teardown |

The probe requires a healthy server and a successful generation before sending the signal. It
runs the server in its own process group, cleans up only that group, and waits for the server.
The stop allowance defaults to 180 seconds: diagnostic stack collection and the CUDA-dump wait
can exceed a minute. Override `env_variables.STOP_WAIT_S` if necessary.

Read the child exit code, final probe message, and platform job status together. A server may
exit with code 137 after handling a fatal signal while the probe itself successfully exits 0.
A setup failure or stop timeout makes the probe fail. Those are different outcomes.

This isolates engine shutdown only. Passing does not establish that a full miles training job,
with Ray actors, optimizer state, and distributed communication, shuts down correctly. A SIGQUIT
or crash-diagnostic message alone does not establish a platform failure either.

The CPU tests use a fake server and need no GPU or SGLang installation:

```bash
pytest frameworks/miles/tests/test_sglang_stop.py
```

They check all four modes, startup failure, and that similarly named unrelated processes survive.

# Check Inkling 2 on Hopper

Run this before a 32-GPU Inkling 2 Small run on H100s. It checks, on one H100 and without a model,
the SGLang code the image's patch adds for Hopper, where the experts run on Marlin's kernels:

- expert LoRA on the Marlin path: the routed LoRA kernels in Marlin's row order give the sorted
  order's deltas bit for bit, and match the torch reference;
- online expert updates: an update repacks into Marlin's existing buffers, byte for byte what a
  fresh repack gives, at the same addresses captured CUDA graphs hold.

```bash
source site.env
databricks air run -f frameworks/miles/diagnostics/inkling2_hopper.yaml -p "$RFT_PROFILE" \
  --override environment.unity_catalog_image="$RFT_MILES_IMAGE"
```

The job prints one PASS or FAIL line per check and exits non-zero if any fails.

If one-H100 compute does not start in your workspace, run it on one 8-GPU node, of which it uses one GPU:
`--override compute.accelerator_type=GPU_8xH100 --override compute.num_accelerators=8`.

# Check Inkling 2 serving on one node

Run this after `stage_model` and before the 4-node training. It starts one Inkling 2 SGLang engine on
one node of 8 H100s with the flags miles gives each engine of the recipes in adapter serving (TP = EP
= 8, LoRA on every linear layer with shared-outer expert adapters, FlashAttention 4, decode CUDA
graphs) and asks it for a completion. That covers the engine's start, which a training run reaches
only after copying the model and its conversion to every node: loading the release's NVFP4 /
MXFP8 experts onto Marlin, allocating the LoRA buffers, and capturing the decode graphs with LoRA.

```bash
source site.env
databricks air run -f frameworks/miles/diagnostics/inkling2_serving.yaml -p "$RFT_PROFILE" \
  --override environment.unity_catalog_image="$RFT_MILES_IMAGE" \
  --override env_variables.RFT_MODEL="$RFT_VOLUME_ROOT/models/Inkling-2-Small@885d78bfca61"
```

It first copies the staged model to node-local disk, as a run does, then prints a PASS or FAIL line
for the engine's start and for the completion. It loads no adapter: the training run's first sync does.
