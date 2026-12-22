# Training with miles

The `rft_miles` adapter runs cookbook tasks on [miles](https://github.com/radixark/miles).
It uses miles' extension hooks rather than a framework fork. See the
[tested recipes](../../README.md#tested-recipes) to choose a model and GPU layout.

## Supported configurations

The adapter uses session server v2. The cookbook's agent sends Chat Completions requests through
the session server, which captures tokens and log-probabilities for training.

- **Qwen3.6-35B-A3B:** separate training and rollout nodes, using `train_async.py`.
- **GLM-5.3-Flash:** upstream model launchers, with training and serving on shared GPUs.
- **Multiple nodes:** one Ray cluster; every node has a local model copy and, where needed,
  a local tool service.

The source revision and download hash are pinned in
[`miles.lock.json`](rft_miles/miles.lock.json). Job startup verifies the source archive and
installs it in editable mode because the upstream launchers need scripts beside the package.

## Building the image

```bash
bash frameworks/miles/image/build.sh rft-miles:<tag>
databricks air images push -p <profile> --source rft-miles:<tag> --catalog <catalog> --schema <schema>
```

In `site.env`, set `RFT_MILES_IMAGE` to the uploaded Unity Catalog image name and
`RFT_MILES_IMAGE_DIGEST` to its digest. The build checks that the reference image matches the
pinned miles revision; update the image and source pin together.

The image packages miles' reference Python environment on the AI Runtime base. To fit the
20 GB image limit, it omits unused packages and prebuilt kernels for unneeded architectures.
The Qwen launcher uses Triton attention and MoE kernels; the Inkling 2 launcher uses SGLang's own
FlashAttention 4, which has Hopper kernels. The [Dockerfile](image/Dockerfile) lists the image
contents and exclusions.

The Inkling 2 Small recipes also need SGLang support for the model, which the reference's SGLang
(the `sglang-miles` branch) lacks: the miles change that added Inkling 2 Small notes that the SGLang
support follows. Until it does, the build applies the cookbook's SGLang patch
([`image/sglang.lock.json`](image/sglang.lock.json) names the commit it applies to and its sha256):

- SGLang main up to the Inkling 2 Small merge (sgl-project/sglang#50186), merged into `sglang-miles`;
- main's Inkling 2 model and kernels and the Inkling 2 LoRA layers of the open SGLang PR #53710,
  wired into `sglang-miles`' member-by-member LoRA loading;
- from the SGLang in miles' Inkling 2 Small release image: the six-member attention LoRA table,
  the routed-expert capture that rollout routing replay needs, the memory-saver regions colocated
  training needs, and the chat renderer miles imports (`sglang.srt.parser.inkling2`);
- the cookbook's own, for H100s (where the experts run on Hopper's Marlin kernels): expert LoRA on
  that path, through #53710's LoRA kernels reading Marlin's rows in their token order, and online
  expert updates repacked into Marlin's buffers in place.

The patch changes Python only, so the reference's compiled extensions stay valid. It passes the
reference's SGLang and miles CPU tests for the LoRA and Inkling paths. Before a run in a new
workspace, check the Hopper code on one H100 without the model
([Check Inkling 2 on Hopper](diagnostics/README.md#check-inkling-2-on-hopper)), then one engine on
one node ([Check Inkling 2 serving](diagnostics/README.md#check-inkling-2-serving-on-one-node)).
`verify_image.py` fails the build if the image does not serve the model. On an image without it, the
recipes' `stage_model` and `train` stop before they download or copy anything. A new reference needs
the patch rebuilt against its `sglang-miles` commit, and the patch goes once `sglang-miles` serves
Inkling 2. On B300s the model's NVFP4 experts also run on FlashInfer's TRT-LLM MoE kernels. The image
leaves those kernels out with every other prebuilt FlashInfer kernel, because they would put it over
the size limit: FlashInfer downloads the cubins on first use. H100s run the experts on Marlin instead.

OfficeQA additionally uses `bm25s`, `databricks-sdk`, and bubblewrap. Optional features such as
MSCCL++ all-reduce, some NVSHMEM bootstraps, and video decoding are not supported by this image.

You also need the [verl image](../verl/README.md#building-the-image) for evaluation. All recipes
use the same vLLM evaluation harness, regardless of which framework trained the model.

## How the adapter works

| Responsibility | Extension | Implementation |
|---|---|---|
| Run an episode | `--custom-agent-function-path`, inline mode | [`agent.py`](rft_miles/agent.py) |
| Keep replayed turns in one conversation branch | `--session-message-matcher` | [`session.py`](rft_miles/session.py) |
| Supply the reward | `--custom-rm-path` | [`reward.py`](rft_miles/reward.py) |
| Check which tokens survive collection | `--session-sample-postprocessor-path` | [`attest.py`](rft_miles/attest.py) |
| Publish a saved checkpoint | `--custom-megatron-post-save-hook-path` | [`checkpoint.py`](rft_miles/checkpoint.py) |
| Resolve and launch the recipe | Model launcher plus `--extra-args` | [`render.py`](rft_miles/render.py), [`launch.py`](rft_miles/launch.py) |

An invalid or infrastructure-failed episode has no reward. miles drops its GRPO group rather
than treating the failure as an incorrect answer. Repeated exclusions stop the run; a judge
outage first pauses scoring for up to `train.judge_outage_wait_s`.

The cookbook's [Qwen launcher](rft_miles/launchers/qwen3_6_35b_a3b.py) matches the verl recipe's
optimizer, loss, parallelism, and training budget. It disables MTP training, speculative decoding,
and **MoE load-balancing loss**. Keep that loss disabled when reproducing the comparison.
Upstream launchers are used for the GLM configurations.

## Known limitations

- **Training shutdown can be reported as a failure.** A checkpoint may be published and node
  scripts may exit successfully while AI Runtime marks the job failed during teardown. Verify
  the checkpoint and logs before retrying. A no-op retry is not a clean training smoke test.
- **Async rollouts use older weights.** The next rollout is generated while the previous one
  trains, so its policy is one update behind. This differs from verl's configurable lag.
- **A retry can create another session branch.** Each branch becomes a sample. The message
  matcher keeps ordinary turns together, but cannot make a changed request history identical.
- **Attestations are separate files.** miles builds samples after the episode finishes, so the
  attestations live under `<episode dir>/attestations`, linked by episode ID.
- **Startup needs the pinned source archive.** An unavailable archive or a hash mismatch stops
  the job before training.

## Diagnosing shutdown

The [SGLang shutdown probe](diagnostics/README.md) tests one server on one H100 without training
or Ray. Use it to distinguish engine signal handling from full training-job teardown. It does
not change checkpoints or suppress crash detection in training.

## Testing

For adapter tests without installing miles:

```bash
pip install -e '.[dev,eval]' --no-deps
pip install pytest pyyaml regex sympy pylatexenc transformers openai
pip install --no-deps -e frameworks/miles
pytest frameworks/miles/tests
```

The framework-API tests also need CPU PyTorch and the pinned miles source. The `miles-api` job
in [the CI workflow](../../.github/workflows/ci.yml) provides the exact setup and verifies the
source hash. These CPU tests check hook signatures, flags, and sample handling; use a GPU smoke
test to check the full training environment.
