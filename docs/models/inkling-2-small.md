# Inkling 2 Small

Inkling 2 Small (`thinkingmachines/Inkling-2-Small`) is a mixture-of-experts model whose experts are
stored in NVFP4 and MXFP8. The cookbook trains LoRA adapters for it with miles on nodes of 8 H100s.
The base model stays frozen: the engines serve the release's quantized experts with the BF16
adapters beside them, and only the adapters are trained and saved.

## Before you start

You need:

- the miles image, built from `frameworks/miles/image` and pushed to your workspace
  ([Building the image](../../frameworks/miles/README.md#building-the-image)). It adds SGLang support
  for Inkling 2, which miles' reference image lacks. Set `RFT_MILES_IMAGE` or
  `RFT_MILES_IMAGE_DIGEST` in `site.env`;
- at least 4 nodes of 8 H100s (`GPU_8xH100`): the trainer's BF16 copy of the model needs 32 GPUs;
- access to the model on Hugging Face through `RFT_HF_TOKEN_SECRET`;
- about 1.2 TB on the volume for the BF16 conversion, and about 2 TB of local disk on each node.

In a new workspace, check the image before the first multi-node run: its Hopper kernels on one GPU
([Check Inkling 2 on Hopper](../../frameworks/miles/diagnostics/README.md#check-inkling-2-on-hopper)),
then serving on one node
([Check Inkling 2 serving](../../frameworks/miles/diagnostics/README.md#check-inkling-2-serving-on-one-node)).

## Recipes

| Recipe | Task | GPUs | Context (tokens) | GPUs per trajectory | Evaluation |
|---|---|---|---|---|---|
| [`math/miles/inkling-2-small_h100x32`](../../recipes/math/miles/inkling-2-small_h100x32/recipe.yaml) | Math | 32 | 5,120 | 1 | none |
| [`search/miles/inkling-2-small_h100x32`](../../recipes/search/miles/inkling-2-small_h100x32/recipe.yaml) | Agentic search | 32 | 43,008 | 16 | during training |
| [`search/miles/inkling-2-small_h100x64`](../../recipes/search/miles/inkling-2-small_h100x64/recipe.yaml) | Agentic search | 64 | 12,288 | 4 | none |
| [`officeqa/miles/inkling-2-small_h100x64`](../../recipes/officeqa/miles/inkling-2-small_h100x64/recipe.yaml) | OfficeQA | 64 | 98,304 | 32 | none |

Run them as any other recipe ([Running recipes](../running-recipes.md)):

```bash
python -m rft_cookbook.air.chain search/miles/inkling-2-small_h100x32 ink2s-search-01
```

`stage_model` downloads the release and converts it to BF16 on 4 nodes; later runs reuse the
conversion. The search recipes also need `RFT_VS_INDEX`, and the OfficeQA recipe stages and calibrates
its judge before training.

## Context and GPU layout

In the multi-turn recipes a GPU holds at most 3,072 tokens of a trajectory
(`--max-tokens-per-gpu 3072`). Context parallelism splits a trajectory over several GPUs, so a recipe's
context is at most its GPUs per trajectory times 3,072. More tokens per GPU run out of memory on the GPU
that holds the most-routed experts, because every expert takes tokens from every data-parallel group.

To change the context, change three settings together:

- `agent.max_response_tokens`: the context minus the 2,048-token prompt;
- `--context-parallel-size` in `rollout.extra_args`: at least the context divided by 3,072. It must
  divide the job's GPU count, and the quotient is the number of data-parallel groups;
- `--sglang-context-length`: the context plus one 4,096-token turn, so that an engine holds the whole
  trajectory.

Keep `--allgather-cp`: Inkling 2 supports miles' all-gather layout only, not its default zigzag one.
The OfficeQA recipe, for example, runs the task's 98,304-token context over 32 GPUs with
`--context-parallel-size 32` and `--sglang-context-length 102400`. The 32-GPU search recipe's 43,008-token
context needs at least 14 GPUs a trajectory; it takes 16, because the count must divide its 32.

## Log-probabilities

`--log-probs-backend fused_lm_head` computes log-probabilities from tiles of the output layer, so no GPU
builds its full FP32 logits (3,072 tokens × 201,088 vocabulary entries × 4 bytes, about 2.3 GiB). The
32-GPU search recipe and the OfficeQA recipe use it, and a long run on 32 GPUs needs it. It requires the
miles commit that [`miles.lock.json`](../../frameworks/miles/rft_miles/miles.lock.json) pins.

## Evaluation

vLLM cannot serve the model with its adapters, so the `baseline_eval`, `export` and `eval` stages do not
apply. Set `eval.in_train: true` instead: miles scores the task's eval rows on the training engines before
the first update and after the last, and `compare` pairs the two evaluations. It takes one sample per
question and needs `compare` in the stages. To evaluate the OfficeQA recipe this way:

```bash
python -m rft_cookbook.air.chain officeqa/miles/inkling-2-small_h100x64 oqa-eval-01 --set \
  'eval.in_train=true eval.samples=1 eval.temperature=1.0 eval.top_p=1.0 eval.top_k=-1
   eval.probe_splits=[probe] stages=[prep,stage_model,stage_judge,calibrate,train,compare]'
```

## Training settings

The recipes use upstream miles' LoRA settings for the model: rank and alpha 32, learning rate 5e-5,
GRPO groups of 8 samples, truncated importance sampling for the gap between the BF16 trainer and the
quantized engines, and routing replay, which trains each expert on the tokens the engines sent it. An
update trains on `train.rollout_batch_size` × `train.n_samples_per_prompt` samples, 64 in the search and
OfficeQA recipes, split over the data-parallel groups.

miles saves the adapters and their optimizer state on each node's local disk
(`checkpoint.location: local`), and every save is published to the run's checkpoints on the volume. A
resumed run restores both.

## Limitations

- The engines serve the adapters beside the quantized base; merged weights are not supported.
- Training and generation take turns on the same GPUs, so each update waits for its slowest
  trajectory. miles' fully asynchronous mode is not set up for this model.
- There is no export and no standalone evaluation; evaluate during training.
- The recipes run on H100s only. Upstream's recipe for the model targets B300s.
