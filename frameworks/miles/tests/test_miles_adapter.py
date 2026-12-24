"""The miles adapter on CPU: the resolved launcher arguments, the agent function against a scripted
chat endpoint, the reward hook, in-place checkpoint publishing, and the checked-in jobs."""
from __future__ import annotations

import asyncio
import os
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from rft_cookbook.agent.harness import ByteCounter, ChatTurn
from rft_cookbook.air.jobs import JOB_ENV, SNAPSHOT_PATHS, data_key
from rft_cookbook.checkpoints import CheckpointStore
from rft_cookbook.recipe import load_recipe, recipes_root
from rft_miles import agent, checkpoint, reward
from rft_miles.render import LAUNCHER, conversion_commit, resolve_run, stage_job

SITE = {"volume_root": "/Volumes/cat/sch/vol/rft"}
RECIPE = "math/miles/glm-5.3-flash_b300x32"
QWEN = "officeqa/miles/qwen3.6-35b-a3b_h100x16"
ROOT = recipes_root()


def resolve(tmp_path, overrides=()):
    out = resolve_run(RECIPE, site=SITE, run_id="glm-test-01", overrides=list(overrides), out=tmp_path / "run")
    return out, json.loads((out / "plan.json").read_text()), json.loads((out / "miles.json").read_text())


def _flags(args):
    """--flag value pairs; a flag without a value (--no-...) maps to True."""
    flags, i = {}, 0
    while i < len(args):
        valued = i + 1 < len(args) and not args[i + 1].startswith("--")
        flags[args[i]] = args[i + 1] if valued else True
        i += 2 if valued else 1
    return flags


def test_the_cookbook_hooks_ride_on_upstreams_launcher(tmp_path):
    out, plan, launcher = resolve(tmp_path)
    assert launcher["script"] == "scripts/run_glm5_3_flash.py"
    options = dict(zip(launcher["options"][::2], launcher["options"][1::2]))
    assert options["--model-name"] == "GLM-5.3-Flash" and options["--num-gpus-per-node"] == "8"
    assert options["--num-rollout"] == "3" and options["--rollout-max-response-len"] == "4096"
    extra = launcher["extra_args"]
    flags = _flags(extra)
    assert flags["--custom-generate-function-path"] == "miles.rollout.generate_hub.agentic_tool_call.generate"
    assert flags["--custom-agent-function-path"] == "rft_miles.agent.run" and flags["--use-session-server"] == "v2"
    assert flags["--session-message-matcher"] == "rft_miles.session.matches" and "--tito-model" not in flags
    assert flags["--custom-agent-function-mode"] == "inline"   # the episode sink outlives an episode
    assert flags["--save-debug-event-data"].startswith(plan["local_dir"])   # appended to: not on the Volume
    assert flags["--no-log-inference-engine-weight-checksums"] is True
    assert flags["--custom-rm-path"] == "rft_miles.reward.reward"
    assert flags["--custom-megatron-post-save-hook-path"] == "rft_miles.checkpoint.publish"
    assert flags["--save"] == flags["--load"] == plan["checkpoints"] == "/Volumes/cat/sch/vol/rft/runs/glm-test-01/checkpoints"
    assert flags["--use-checkpoint-opt-param-scheduler"] is True   # a resume to more rollouts loads
    assert flags["--sglang-tool-call-parser"] == "glm47" and flags["--rollout-batch-size"] == "4"
    assert flags["--sglang-sampling-defaults"] == "openai"
    assert shlex.split(shlex.join(extra)) == extra   # survives upstream's --extra-args string
    assert "--custom-megatron-before-train-step-hook-path" not in flags and "--observe-training-entropy" not in flags
    _, _, watched = resolve(tmp_path / "diag", ["train.diagnostics=true"])
    watched_flags = _flags(watched["extra_args"])
    assert watched_flags["--custom-megatron-before-train-step-hook-path"] == "rft_miles.diagnostics.before_train_step"
    assert watched_flags["--observe-training-entropy"] is True
    # the math quickstart's prepared data serves this recipe too
    quickstart = load_recipe("math/verl/qwen3.5-2b_h100x8")
    assert plan["data_dir"].rsplit("/", 1)[1] == data_key(quickstart, plan["task_version"])
    assert plan["megatron_dir"] == plan["model_dir"] + "-megatron-" + conversion_commit()[:12]


@pytest.mark.parametrize("override,message", [("compute.nodes=0", "at least 1"),
                                              ("train.save_interval=0", "save_interval"),
                                              ("model.tool_parser=null", "model.tool_parser"),
                                              ("model.processor_from={id: m, revision: main, files: [f]}",
                                               "processor_from")])
def test_inconsistent_recipes_do_not_resolve(tmp_path, override, message):
    with pytest.raises(ValueError, match=message):
        resolve(tmp_path, [override])


def test_the_full_model_trains_on_four_nodes_in_upstreams_layout(tmp_path):
    out = resolve_run(RECIPE, site=SITE, run_id="glm-full-01", overrides=[], out=tmp_path / "full")
    plan, launcher = json.loads((out / "plan.json").read_text()), json.loads((out / "miles.json").read_text())
    options = dict(zip(launcher["options"][::2], launcher["options"][1::2]))
    assert options["--model-name"] == "GLM-5.3-Flash" and options["--num-nodes"] == "4"
    assert options["--num-gpus-per-node"] == "8"   # upstream's launcher accepts 32 or 64 GPUs for this model
    flags = _flags(launcher["extra_args"])
    assert flags["--save-interval"] == "3" and flags["--n-samples-per-prompt"] == "8"
    assert plan["processor_dir"] is None   # the full model ships its processor


def test_the_qwen_twin_trains_and_evaluates_as_its_verl_recipe_does(tmp_path):
    """The miles recipe of a model with a verl recipe matches it wherever miles allows."""
    from rft_miles.render import launcher_path

    out = resolve_run(QWEN, site=SITE, run_id="oqa-test-01", out=tmp_path / "run",
                      overrides=["eval.baseline_run=oqa-verl-01", "stages=[prep,stage_model,stage_judge,calibrate,"
                                 "train,export,eval,compare]"])
    plan, launcher = json.loads((out / "plan.json").read_text()), json.loads((out / "miles.json").read_text())
    recipe = yaml.safe_load((out / "recipe.yaml").read_text())
    twin = load_recipe("officeqa/verl/qwen3.6-35b-a3b_h100x16")
    for section in ("data", "agent", "scoring"):
        assert recipe[section] == twin[section], section
    assert {k: v for k, v in recipe["eval"].items() if k not in ("accelerator", "timeout_minutes", "baseline_run")} == \
        {k: v for k, v in twin["eval"].items() if k != "baseline_run"} | {"seed": None}
    assert (recipe["model"]["id"], recipe["model"]["revision"]) == (twin["model"]["id"], twin["model"]["revision"])
    assert plan["baseline_dir"] == "/Volumes/cat/sch/vol/rft/runs/oqa-verl-01/eval/baseline"   # the verl run's
    assert plan["data_dir"] == plan["data_dir"].replace("oqa-test-01", "") and "officeqa" in plan["data_dir"]
    t, v = recipe["train"], twin["train"]
    assert t["num_rollout"] == v["total_training_steps"] and t["rollout_batch_size"] == v["ppo_mini_batch_size"]
    assert t["n_samples_per_prompt"] == v["rollout_n"]
    assert (t["lr"], t["kl_loss_coef"], t["seed"]) == (v["lr"], v["kl_loss_coef"], v["seed"])
    flags = _flags(launcher["extra_args"])
    assert flags["--global-batch-size"] == "16" and flags["--kl-loss-coef"] == "0.01" and flags["--lr"] == "1e-06"
    assert flags["--rollout-max-prompt-len"] == "2048" and flags["--max-seq-len"] == "98304"   # verl's 2048 + 96256
    assert flags["--tito-model"] == "qwen36"   # Qwen3.6's appendable template and token boundary
    assert flags["--save-hf"] == f"{plan['checkpoints']}/iter_{{rollout_id:07d}}/hf"
    assert launcher_path(recipe, Path("/miles")).name == "qwen3_6_35b_a3b.py"   # the cookbook's own launcher
    assert launcher_path(load_recipe(RECIPE), Path("/miles")) == Path("/miles/scripts/run_glm5_3_flash.py")
    assert plan["abort_file"] == f"{plan['run_dir']}/train/ABORT.json"
    with pytest.raises(ValueError, match="baseline_eval"):   # a borrowed baseline is not evaluated again
        resolve_run(QWEN, site=SITE, run_id="oqa-test-02", out=tmp_path / "run2", overrides=["eval.baseline_run=x-01"])


def _cookbook_launcher(monkeypatch, ref: str):
    """A recipe's cookbook launcher, imported against a stand-in for miles' command_utils."""
    import dataclasses
    import importlib.util
    import sys
    import types

    from rft_miles.render import launcher_path

    stub = types.ModuleType("miles.utils.external_utils.command_utils")

    @dataclasses.dataclass
    class ExecuteTrainConfig:
        num_nodes: int = 1

    stub.ExecuteTrainConfig, stub.create_run_id, stub.dataclass_cli = ExecuteTrainConfig, lambda: "run", lambda f: f
    for name in ("miles", "miles.utils", "miles.utils.external_utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "miles.utils.external_utils.command_utils", stub)
    sys.modules["miles.utils.external_utils"].command_utils = stub
    monkeypatch.setitem(sys.modules, "typer", types.ModuleType("typer"))
    path = launcher_path(load_recipe(ref), Path("/miles"))
    spec = importlib.util.spec_from_file_location("rft_test_launcher", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


# every option the adapter passes a launcher (rft_miles.render.resolve_run)
ADAPTER_OPTIONS = {"model_name", "num_nodes", "num_gpus_per_node", "hf_checkpoint", "ckpt_dir", "num_rollout",
                   "rollout_max_response_len", "train_offload_dir", "run_id", "extra_args"}


def test_the_cookbook_launcher_trains_no_mtp_and_matches_verls_algorithm(monkeypatch):
    """Against a stand-in for miles' command_utils: the train arguments the launcher builds."""
    import dataclasses

    module = _cookbook_launcher(monkeypatch, QWEN)
    args = module.ScriptArgs(hf_checkpoint="/hf", ckpt_dir="/ckpt", extra_args="--lr 2e-6")
    train = module.train_args(args)
    assert "mtp" not in train.lower() and "speculative" not in train   # verl trains no MTP, decodes plainly
    flags = _flags(train.split())
    assert flags["--ref-load"] == "/ckpt/qwen3.6-35B-A3B_torch_dist" and flags["--hf-checkpoint"] == "/hf"
    assert (flags["--weight-decay"], flags["--adam-beta2"], flags["--eps-clip-c"]) == ("0.01", "0.999", "3.0")
    assert flags["--calculate-per-token-loss"] is True
    # verl trains with no load-balancing loss (moe_router_load_balancing_type='none')
    assert (flags["--moe-aux-loss-coeff"], flags["--moe-router-load-balancing-type"]) == ("0", "none")
    assert (flags["--tensor-model-parallel-size"], flags["--context-parallel-size"],
            flags["--expert-model-parallel-size"]) == ("2", "4", "8")
    assert flags["--sglang-sampling-defaults"] == "openai" and flags["--rollout-top-k"] == "-1"
    # no FlashInfer TRT-LLM kernels to build at start-up (the image has no prebuilt copies)
    assert flags["--sglang-attention-backend"] == flags["--sglang-moe-runner-backend"] == "triton"
    assert flags["--log-probs-backend"] == "fused"   # no fp32 copy of the logits on an 80 GB GPU
    # the trainer's allocator grows its segments, as the shell that runs the command reads it
    (env,) = [shlex.split(part)[0] for part in train.split("--train-env-vars")[1:]]
    assert json.loads(env) == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    # separate GPUs, as verl's separate_async: the first node trains, the second serves
    assert "--colocate" not in flags and "--offload-train" not in flags
    assert (flags["--actor-num-nodes"], flags["--actor-num-gpus-per-node"], flags["--rollout-num-gpus"]) == ("1", "8", "8")
    assert flags["--rollout-num-gpus-per-engine"] == "8"
    with pytest.raises(SystemExit, match="even number"):
        module.train_args(module.ScriptArgs(num_nodes=1))
    assert train.split()[-2:] == ["--lr", "2e-6"]   # the cookbook's --extra-args come last and win
    launched = {}
    module.ScriptArgs.create_backend = lambda self: SimpleNamespace(execute_train=lambda **kw: launched.update(kw))
    monkeypatch.setattr(module, "network_env", lambda: {"NCCL_NET": "IB"})   # an InfiniBand node
    module.execute(args)
    assert launched["train_script"] == "train_async.py"   # the next rollout generates while one trains
    assert launched["extra_env_vars"]["NCCL_NET"] == "IB"
    assert ADAPTER_OPTIONS <= {f.name for f in dataclasses.fields(module.ScriptArgs)}   # all the adapter passes


COOKBOOK_LAUNCHED = sorted(ref for p in recipes_root().glob("*/miles/*/recipe.yaml")
                           if load_recipe(ref := str(p.parent.relative_to(recipes_root())))["model"]["launcher"]
                           .startswith("rft_miles/"))


@pytest.mark.parametrize("ref", COOKBOOK_LAUNCHED)
def test_every_update_splits_evenly_over_the_trainers_data_parallel_ranks(monkeypatch, tmp_path, ref):
    """Megatron refuses a global batch its data-parallel ranks cannot share equally, once the GPUs are up. The
    batch is the recipe's and the layout the launcher's, with any flag the recipe gives again (its extra args
    come last and replace the launcher's), so only the two together show it (32 ranks, 16 samples)."""
    import dataclasses
    import math

    module = _cookbook_launcher(monkeypatch, ref)
    launcher = json.loads((resolve_run(ref, site=SITE, run_id="dp-test-01", out=tmp_path / "run")
                           / "miles.json").read_text())
    fields = {f.name: f.type for f in dataclasses.fields(module.ScriptArgs)}
    options = {flag[2:].replace("-", "_"): value
               for flag, value in zip(launcher["options"][::2], launcher["options"][1::2])}
    trainer = _flags(module.train_args(module.ScriptArgs(**{k: fields[k](v) for k, v in options.items()})).split())
    trainer |= _flags(launcher["extra_args"])
    ranks =int(trainer["--actor-num-nodes"]) * int(trainer["--actor-num-gpus-per-node"])
    model_parallel = math.prod(int(trainer[f"--{kind}-parallel-size"])
                               for kind in ("tensor-model", "pipeline-model", "context"))
    data_parallel, rest = divmod(ranks, model_parallel)
    batch = int(_flags(launcher["extra_args"])["--global-batch-size"])
    assert rest == 0 and batch % data_parallel == 0, f"{batch} samples an update over {data_parallel} ranks"


INKLING = ("math/miles/inkling-2-small_h100x32", "officeqa/miles/inkling-2-small_h100x64",
           "search/miles/inkling-2-small_h100x64", "search/miles/inkling-2-small_h100x32")


@pytest.mark.parametrize("ref,context,nodes,cp,backend", [(INKLING[0], "5120", "4", 1, None),
                                                          (INKLING[1], "98304", "8", 32, "fused_lm_head"),
                                                          (INKLING[2], "12288", "8", 4, None),
                                                          (INKLING[3], "43008", "4", 16, "fused_lm_head")])
def test_inkling_trains_lora_on_h100_nodes_and_saves_on_local_disk(tmp_path, ref, context, nodes, cp, backend):
    from rft_miles.render import launcher_path

    # on the pinned miles as it is: adapter serving needs nothing upstream lacks
    out = resolve_run(ref, site=SITE, run_id="ink-test-01", overrides=[], out=tmp_path / "run")
    plan, launcher = json.loads((out / "plan.json").read_text()), json.loads((out / "miles.json").read_text())
    recipe = yaml.safe_load((out / "recipe.yaml").read_text())
    assert launcher_path(recipe, Path("/miles")).name == "inkling2_small.py"   # the cookbook's own launcher
    options = dict(zip(launcher["options"][::2], launcher["options"][1::2]))
    assert (options["--model-name"], options["--num-nodes"], options["--num-gpus-per-node"]) == ("Inkling2", nodes, "8")
    assert (options["--lora-rank"], options["--lora-alpha"]) == ("32", "32")
    flags = _flags(launcher["extra_args"])
    # the frozen base is the launcher's to load; the adapters save on this node and are published as copies
    assert "--load" not in flags and flags["--save"] == plan["local_checkpoints"]
    assert plan["local_checkpoints"].startswith(plan["local_dir"]) and plan["resume_dir"].startswith(plan["local_dir"])
    assert flags["--use-checkpoint-opt-param-scheduler"] is True   # a resume to more rollouts keeps its schedule
    assert flags["--tito-model"] == flags["--sglang-reasoning-parser"] == "inkling"
    # SGLang's Inkling 2 parser, as miles' launcher gets by default
    assert flags["--sglang-tool-call-parser"] == "inkling2"
    assert flags["--lr"] == "5e-05" and "--check-lora-weight-equal" not in flags   # adapter serving's (launcher)
    assert flags["--max-seq-len"] == context
    if cp > 1:   # a multi-turn trajectory over several GPUs, in the all-gather layout Inkling 2 takes
        assert int(flags["--context-parallel-size"]) == cp and flags["--allgather-cp"] is True
        # one trajectory a micro-batch (miles' budget: --max-tokens-per-gpu times the CP size), and an engine
        # context that holds it with room for one more turn
        assert int(context) <= int(flags["--max-tokens-per-gpu"]) * cp
        assert int(flags["--sglang-context-length"]) == int(context) + 4096
        # a GPU holds 3,072 tokens of a trajectory, at any context
        assert flags["--max-tokens-per-gpu"] == "3072"
        # beside a GPU's FP32 logits, their log-softmax a chunk of rows at a time
        assert flags["--log-probs-chunk-size"] == "1024"
    else:
        assert "--context-parallel-size" not in flags   # the launcher's CP 1: a math episode fits a GPU
    # whole logits, or miles' tiled op where a recipe asks for it: the pinned fork lets it take the adapted output
    # layer, which native Inkling 2 LoRA keeps in upstream's layout (miles' registry: fixed_targets)
    assert flags.get("--log-probs-backend") == backend and "--target-modules" not in flags
    # the conversion takes 4 nodes, whose 32 GPUs hold the BF16 weights; a 64-GPU trainer reshards it on load
    assert recipe["compute"]["stage_nodes"] == 4 and recipe["compute"]["nodes"] == int(nodes)
    # the shared data and the conversion of the pinned miles, as every miles recipe
    assert plan["megatron_dir"] == plan["model_dir"] + "-megatron-" + conversion_commit()[:12]


def test_the_lock_fetches_the_commit_it_pins():
    from rft_miles.render import LOCK

    assert LOCK["tarball"] == f"https://codeload.github.com/{LOCK['repository']}/tar.gz/{LOCK['commit']}"
    assert len(LOCK["tarball_sha256"]) == 64 and len(LOCK["commit"]) == 40


def test_a_fork_commit_loads_the_conversions_of_the_upstream_commit_it_names(monkeypatch, tmp_path):
    """A fork's commit that leaves upstream's converter as it is loads the torch_dist conversions of the commit
    it names (miles.lock.json conversion_commit), so re-pinning it does not convert the model again; a pin
    without the field keys them by its own commit. The job still runs the pinned source."""
    from rft_miles import render

    def plan(name):
        out = resolve_run(INKLING[0], site=SITE, run_id="lock-test-01", overrides=[], out=tmp_path / name)
        return json.loads((out / "plan.json").read_text())

    monkeypatch.setitem(render.LOCK, "commit", "f" * 40)
    monkeypatch.setitem(render.LOCK, "conversion_commit", "c" * 40)
    fork = plan("fork")
    assert fork["megatron_dir"].endswith("-megatron-" + "c" * 12) and fork["miles_commit"] == "f" * 40
    monkeypatch.delitem(render.LOCK, "conversion_commit")
    assert plan("own")["megatron_dir"].endswith("-megatron-" + "f" * 12)


@pytest.mark.parametrize("overrides,message", [(["checkpoint.location=volume"], "node-local disk"),
                                               (["train.save_hf=true"], "adapters only"),
                                               (["train.lora_rank=-1"], "positive"),
                                               (["compute.stage_nodes=5"], "stage_nodes")])
def test_a_lora_recipe_saves_locally(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        resolve_run(INKLING[0], site=SITE, run_id="ink-test-02", overrides=overrides, out=tmp_path / "run")


def test_a_checkpoint_location_is_volume_or_local(tmp_path):
    with pytest.raises(ValueError, match="checkpoint.location"):
        resolve(tmp_path, ["checkpoint.location=elsewhere"])
    _, plan, launcher = resolve(tmp_path / "volume")   # a full model saves where it resumes from
    flags = _flags(launcher["extra_args"])
    assert flags["--save"] == flags["--load"] == plan["checkpoints"] and "--lora-rank" not in launcher["options"]


def test_the_inkling_launcher_trains_lora_in_upstreams_layout(monkeypatch):
    """Against a stand-in for miles' command_utils: the train arguments the Inkling launcher builds."""
    import dataclasses

    module = _cookbook_launcher(monkeypatch, INKLING[0])
    args = module.ScriptArgs(hf_checkpoint="/hf", ckpt_dir="/ckpt", train_offload_dir="/local/offload", lora_rank=32,
                             extra_args="--lr 1e-5")
    train = module.train_args(args)
    flags = _flags(train.split())
    # the base loads as the reference checkpoint: miles then loads it without optimizer state, and a resumed
    # adapter (--lora-adapter-path) restores its own optimizer state, which --no-load-optim would drop
    assert flags["--ref-load"] == "/ckpt/inkling2_torch_dist" and flags["--hf-checkpoint"] == "/hf"
    assert "--load" not in flags and "--no-load-optim" not in flags and "--finetune" not in flags
    assert flags["--megatron-to-hf-mode"] == "raw"
    # experts over every GPU, attention at TP1 and without context parallelism
    assert (flags["--tensor-model-parallel-size"], flags["--context-parallel-size"],
            flags["--expert-model-parallel-size"]) == ("1", "1", "8")
    assert (flags["--lora-rank"], flags["--sglang-max-lora-rank"], flags["--lora-alpha"]) == ("32", "32", "32")
    # adapter serving (the default): the engines keep their quantized base and check the trainer's adapters
    assert flags["--lora-base-cpu-backup"] is True and flags["--experts-shared-outer-loras"] is True
    assert flags["--check-lora-weight-equal"] is True
    # H100: the experts take most of an engine GPU, and the trainer's batches are smaller than on B300s
    assert (flags["--sglang-mem-fraction-static"], flags["--max-tokens-per-gpu"]) == ("0.85", "6144")
    assert flags["--use-tis"] is True and flags["--use-rollout-routing-replay"] is True
    assert flags["--colocate"] is True and flags["--rollout-num-gpus-per-engine"] == flags["--sglang-ep-size"] == "8"
    assert (flags["--offload-train-target"], flags["--offload-train-disk-dir"]) == ("disk", "/local/offload")
    assert (flags["--weight-decay"], flags["--adam-beta2"]) == ("0.1", "0.98")
    assert train.split()[-2:] == ["--lr", "1e-5"]   # the cookbook's --extra-args come last and win
    # stage_model converts in the trainer's layout, on the training nodes
    convert = load_recipe(INKLING[0])["model"]["convert_args"].split()
    assert convert == module.parallel_args(module.ScriptArgs(num_nodes=4, num_gpus_per_node=8)).split()
    with pytest.raises(SystemExit, match="LoRA only"):
        module.train_args(module.ScriptArgs())
    launched = {}
    module.ScriptArgs.create_backend = lambda self: SimpleNamespace(execute_train=lambda **kw: launched.update(kw))
    module.execute(args)
    assert launched["megatron_model_type"] == "inkling2" and "train_script" not in launched   # upstream's train.py
    assert "NCCL_CUMEM_ENABLE" not in launched["extra_env_vars"]
    module.execute(module.ScriptArgs(num_nodes=2, lora_rank=32))
    assert launched["extra_env_vars"]["NCCL_CUMEM_ENABLE"] == "1"   # cross-node NVLink needs NCCL's cuMem buffers
    # the actors see only what the launcher hands miles: on an InfiniBand node, NCCL's own transport
    monkeypatch.setattr(module, "network_env", lambda: {"NCCL_NET": "IB"})
    module.execute(args)
    assert launched["extra_env_vars"]["NCCL_NET"] == "IB"
    assert ADAPTER_OPTIONS | {"lora_rank", "lora_alpha"} <= {
        f.name for f in dataclasses.fields(module.ScriptArgs)}


def _lora_save(save: Path, rollout_id: int) -> Path:
    """What miles writes for one LoRA save: the rollout side's state, then the adapter directory it commits
    through a symlink (iter_N/adapter -> .adapter.<commit>)."""
    state = save / "rollout" / str(rollout_id) / "data_source"
    state.mkdir(parents=True)
    (state / "state.pt").write_bytes(b"s" * 5)
    iteration = save / f"iter_{rollout_id:07d}"
    physical = iteration / f".adapter.{rollout_id:016x}"
    (physical / "adapter_state").mkdir(parents=True)
    (physical / "adapter_state" / "__0_0.distcp").write_bytes(b"a" * 64)
    (physical / "training_state.json").write_text(json.dumps({"iteration": rollout_id, "first_rollout": 0}))
    (physical / "adapter_parametrization.json").write_text("{}")
    (iteration / "adapter").symlink_to(physical.name)
    return iteration


def test_a_local_lora_save_is_published_as_a_copy_with_its_rollout_state(tmp_path, capsys):
    save, store_root = tmp_path / "local" / "checkpoints", tmp_path / "volume" / "checkpoints"
    checkpoint.write_store_target(save, str(store_root), hash_files=True)
    for rollout_id in (0, 1):
        iteration = _lora_save(save, rollout_id)
        checkpoint.publish(SimpleNamespace(), rollout_id, str(iteration), None)
    store = CheckpointStore(store_root)
    latest = store.latest()
    assert (latest.step, latest.name, latest.location) == (2, "iter_0000001", str(store_root / "iter_0000001"))
    assert latest.manifest["bundle"]["resumes"] == ["adapter", "optimizer", "scheduler"]
    copied = store_root / "iter_0000001" / "adapter"
    assert copied.is_dir() and not copied.is_symlink()   # the volume holds the adapter itself, not miles' link
    assert {f["path"] for f in latest.manifest["files"]} == {
        "adapter/adapter_state/__0_0.distcp", "adapter/training_state.json", "adapter/adapter_parametrization.json"}
    assert all("sha256" in f for f in latest.manifest["files"])   # the recipe's checkpoint.hash_files
    assert (store_root / "rollout" / "1" / "data_source" / "state.pt").read_bytes() == b"s" * 5
    # the node keeps its newest save only: the store holds the rest
    assert sorted(p.name for p in save.glob("iter_*")) == ["iter_0000001"]
    assert sorted(p.name for p in (save / "rollout").iterdir()) == ["1"]
    assert "published iter_0000001 (step 2)" in capsys.readouterr().out
    unfinished = save / "iter_0000002"
    (unfinished / "adapter").mkdir(parents=True)   # no adapter_parametrization.json: not committed
    (save / "rollout" / "2").mkdir()
    with pytest.raises(RuntimeError, match="completion marker"):
        checkpoint.publish(SimpleNamespace(), 2, str(unfinished), None)


def test_a_multi_node_lora_save_is_published_from_every_node(tmp_path, monkeypatch):
    """Each node's disk holds its own ranks' shards; rank 0's node also the commit, its markers and the
    rollout-side state. The hook has every node copy what it holds, then publishes the bundle in place."""
    nodes = [tmp_path / f"node{rank}" / "checkpoints" for rank in range(2)]
    store_root = tmp_path / "volume" / "checkpoints"
    for save in nodes:
        checkpoint.write_store_target(save, str(store_root), hash_files=False)
    iteration = _lora_save(nodes[0], 3)
    other = nodes[1] / iteration.name / f".adapter.{3:016x}" / "adapter_state"
    other.mkdir(parents=True)
    (other / "__1_0.distcp").write_bytes(b"b" * 32)   # rank 1's shard, on the other node only
    (nodes[1] / iteration.name / ".adapter.00000000000000aa.deleting").mkdir()   # miles' retired commit

    def every_node(fn, save, *rest):   # what the Ray tasks do: one call per node, each with its own disk
        return [fn(str(node), *rest) for node in nodes]

    monkeypatch.setattr(checkpoint, "on_every_node", every_node)
    checkpoint.publish(SimpleNamespace(), 3, str(iteration), None)
    latest = CheckpointStore(store_root).latest()
    assert latest.name == "iter_0000003" and latest.step == 4
    assert {f["path"] for f in latest.manifest["files"]} == {
        "adapter/adapter_state/__0_0.distcp", "adapter/adapter_state/__1_0.distcp",
        "adapter/training_state.json", "adapter/adapter_parametrization.json"}
    assert (store_root / "rollout" / "3" / "data_source" / "state.pt").is_file()


@pytest.mark.parametrize("in_train", [False, True])
def test_a_resumed_lora_run_restores_its_newest_adapter_beside_its_rollout_state(tmp_path, monkeypatch, in_train):
    from rft_miles import launch

    site = {"volume_root": str(tmp_path / "vol"), "local_root": str(tmp_path / "local")}
    overrides = ["train.num_rollout=3", *(IN_TRAIN if in_train else [])]
    out = resolve_run(INKLING[0], site=site, run_id="ink-resume-01", overrides=overrides, out=tmp_path / "run")
    recipe, paths = launch._load(out)
    save = Path(paths["local_checkpoints"])
    checkpoint.write_store_target(save, paths["checkpoints"], hash_files=False)
    checkpoint.publish(SimpleNamespace(), 1, str(_lora_save(save, 1)), None)
    store = CheckpointStore(paths["checkpoints"])
    commands = []

    def run(command, abort_file, cwd):   # miles trains the third rollout and publishes it
        commands.append(command)
        checkpoint.publish(SimpleNamespace(), 2, str(_lora_save(save, 2)), None)
        return 0

    monkeypatch.setattr(launch, "run_until_abort", run)
    monkeypatch.setenv("RFT_MILES_SRC", str(tmp_path / "miles"))
    latest = store.latest()
    launch._run_miles(recipe, paths, out, latest, 3, 7, launch._restore_adapter(store, latest, paths))
    extra = shlex.split(commands[0][commands[0].index("--extra-args") + 1])
    adapter = Path(extra[extra.index("--lora-adapter-path") + 1])
    # where miles looks on a resume: <root>/iter_N/adapter, and the rollout side in <root>/rollout/N
    assert adapter == Path(paths["resume_dir"]) / "iter_0000001" / "adapter"
    assert (adapter / "training_state.json").is_file() and not adapter.is_symlink()
    assert (Path(paths["resume_dir"]) / "rollout" / "1" / "data_source" / "state.pt").is_file()
    assert store.latest().step == 3
    # eval.in_train: the resumed run evaluates after its last update only, as its agent expects
    assert ("--skip-eval-before-train" in extra) == in_train


def test_a_model_the_images_sglang_lacks_stops_its_stages_before_anything_is_copied(tmp_path, monkeypatch):
    from rft_miles import launch

    site = {"volume_root": str(tmp_path / "vol"), "local_root": str(tmp_path / "local")}
    out = resolve_run(INKLING[0], site=site, run_id="ink-guard-01", overrides=[], out=tmp_path / "run")
    recipe, paths = launch._load(out)
    assert recipe["model"]["sglang_module"] == "sglang.srt.models.inkling2"
    copied = []
    monkeypatch.setattr(launch, "_copy_dir", lambda source, target: copied.append(target))
    monkeypatch.setattr(launch.importlib.util, "find_spec", lambda name: None)
    for stage in (launch.stage_model, launch.train):
        with pytest.raises(SystemExit, match="has no sglang.srt.models.inkling2"):
            stage(recipe, paths, out)
    assert not copied and not Path(paths["checkpoints"]).exists()


def test_a_checkpoint_lacking_processor_files_gets_them_on_its_local_copy(tmp_path):
    """model.processor_from: staged without weights, its files copied into the node-local model."""
    from rft_miles.launch import _add_processor_files

    source = ("{id: zai-org/GLM-5.3-Flash, revision: eb9eb208eb0d988989d07a6a12d0fdeb5f52574a, "
              "files: [processor_config.json]}")
    out, plan, _ = resolve(tmp_path, [f"model.processor_from={source}"])
    assert plan["processor_dir"].endswith("/models/GLM-5.3-Flash@eb9eb208eb0d-tokenizer")   # the judge's tokenizer dir
    recipe = yaml.safe_load((out / "recipe.yaml").read_text())
    local = {"processor_dir": str(tmp_path / "processor"), "local_hf": str(tmp_path / "local")}
    for directory in local.values():
        Path(directory).mkdir()
    (tmp_path / "processor" / "processor_config.json").write_text("{}")
    _add_processor_files(recipe, local)
    assert (tmp_path / "local" / "processor_config.json").read_text() == "{}"


def test_the_agent_function_runs_and_scores_one_episode(tmp_path, monkeypatch):
    seen = []

    class ScriptedClient:
        def __init__(self, **kwargs):
            seen.append(kwargs)

        async def complete(self, messages, tools, max_tokens):
            assert messages[0]["role"] == "system" and tools
            return ChatTurn(text="</think>\n\nThe sum is \\boxed{4}.")

    monkeypatch.setattr(agent, "OpenAIChatClient", ScriptedClient)
    monkeypatch.setattr(agent, "TemplateCounter", lambda tokenizer, kwargs: ByteCounter())
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda path: object()))
    agent._setup.cache_clear()
    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"task": "math", "budgets": {"max_turns": 2}, "resources": None, "tokenizer": "tok",
                                  "episode_dir": str(tmp_path / "episodes"), "model": {"id": "m"},
                                  "tool_parser": "glm47", "served_model": "model", "request_timeout_s": 60}))
    row = {"id": "q1", "split": "train", "messages": [{"role": "user", "content": "What is 2+2?"}],
           "ground_truth": "4", "metadata": {"level": 1}}
    result = asyncio.run(agent.run("http://router/sessions/s1", None, {"temperature": 0.8, "max_tokens": 1024},
                                   {agent.ROW_KEY: row, agent.CONFIG_KEY: str(config)}))
    assert result[agent.REWARD_KEY] == 1.0 and result["rft_scored"] is True
    assert seen[0]["base_url"] == "http://router/sessions/s1/v1" and seen[0]["temperature"] == 0.8
    sample = SimpleNamespace(metadata=dict(result), index=0)
    assert seen[0]["top_k"] == -1   # sent even when miles passes none: no server default applies
    assert asyncio.run(reward.reward(None, sample)) == 1.0
    # no score: no reward, and miles drops the group (apply_missing_reward_filter) as verl does
    assert asyncio.run(reward.reward(None, SimpleNamespace(metadata={}, index=1))) is None
    # a session's samples come together when the generate function returns several (session server v2)
    assert asyncio.run(reward.reward(None, [sample, SimpleNamespace(metadata={}, index=1)])) == [1.0, None]


IN_TRAIN = ["eval={in_train: true, samples: 1, temperature: 1.0, top_p: 1.0, top_k: -1}",
            "stages=[prep, stage_model, train, compare]"]


def test_an_in_training_evaluation_runs_on_the_training_engines_and_plans_as_the_eval_stages(tmp_path):
    """eval.in_train: miles' eval flags (the eval rows before the first update and after the last, sampled as the
    recipe's eval), and the train stage's eval prompts and plans: both evaluations on a fresh start; on a resume
    the last only, keeping the first one's episodes and setting aside an earlier attempt at the last."""
    from rft_cookbook.data import write_rows
    from rft_miles import launch

    out = resolve_run(INKLING[0], site=SITE, run_id="ink-eval-01", overrides=IN_TRAIN, out=tmp_path / "run")
    recipe, paths = launch._load(out)
    extra, steps = json.loads((out / "miles.json").read_text())["extra_args"], int(recipe["train"]["num_rollout"])
    at = extra.index("--eval-prompt-data")
    assert extra[at + 1: at + 3] == ["math", paths["eval_prompts"]]
    flags = _flags(extra)
    assert (flags["--eval-interval"], flags["--n-samples-per-eval-prompt"]) == (str(steps), "1")
    assert (flags["--eval-temperature"], flags["--eval-top-p"], flags["--eval-top-k"]) == ("1.0", "1.0", "-1")
    # an eval episode has the training episode's budget
    assert int(flags["--eval-max-response-len"]) == int(flags["--max-seq-len"]) - recipe["data"]["max_prompt_tokens"]

    paths = {**paths, **{key: str(tmp_path / name) for key, name in (
        ("agent_config", "agent.json"), ("prompts", "prompts.jsonl"), ("eval_prompts", "eval_prompts.jsonl"),
        ("train_rows", "train.jsonl"), ("eval_rows", "eval.jsonl"), ("eval_dir", "eval"), ("episodes", "episodes"),
        ("abort_file", "abort"))}}

    def row(i, split):
        return {"id": f"q{i}", "split": split, "messages": [{"role": "user", "content": f"What is {i}+{i}?"}],
                "ground_truth": str(2 * i), "metadata": {}}

    write_rows(tmp_path / "train.jsonl", [row(1, "train")])
    write_rows(tmp_path / "eval.jsonl", [row(2, "heldout"), row(3, "probe")])
    launch._agent_inputs(recipe, paths)
    labels = ["baseline", f"step_{steps}"]
    assert [e["label"] for e in json.loads((tmp_path / "agent.json").read_text())["evaluations"]] == labels
    prompts = [json.loads(line) for line in (tmp_path / "eval_prompts.jsonl").read_text().splitlines()]
    assert [p["metadata"][agent.ROW_KEY]["id"] for p in prompts] == ["q2", "q3"]
    assert all(p["metadata"][agent.EVAL_KEY] is True for p in prompts)
    plans = [json.loads((tmp_path / "eval" / label / "plan.json").read_text()) for label in labels]
    assert plans[0]["ids"] == ["q2", "q3"] and plans[0]["samples"] == 1
    # the pair compare_runs accepts: the same plan but for the checkpoint
    assert {k: v for k, v in plans[0].items() if k != "model"} == {k: v for k, v in plans[1].items() if k != "model"}
    assert plans[0]["model"]["checkpoint"] is None
    assert plans[1]["model"]["checkpoint"] == f"ink-eval-01/iter_{steps - 1:07d}"   # the save after update n

    for label in labels:   # an earlier attempt's episodes
        (tmp_path / "eval" / label / "episodes").mkdir()
        (tmp_path / "eval" / label / "episodes" / "eval-a-00001.jsonl").write_text("{}\n")
    launch._agent_inputs(recipe, paths, resumed=True)
    assert [e["label"] for e in json.loads((tmp_path / "agent.json").read_text())["evaluations"]] == labels[1:]
    assert (tmp_path / "eval" / "baseline" / "episodes" / "eval-a-00001.jsonl").exists()
    assert not list((tmp_path / "eval" / labels[1] / "episodes").glob("*.jsonl"))
    assert list((tmp_path / "eval" / labels[1] / "attempts").glob("*/episodes/eval-a-00001.jsonl"))


@pytest.mark.parametrize("overrides,message", [(["eval.baseline_run=other"], "leave eval.baseline_run unset"),
                                               (["stages=[prep, stage_model, train, eval, compare]"],
                                                "drop eval from stages"),
                                               (["eval.samples=2"], "eval.samples: 1"),
                                               (["eval.top_p=null"], "needs eval.top_p")])
def test_an_in_training_evaluation_is_checked(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        resolve_run(INKLING[0], site=SITE, run_id="ink-eval-02", overrides=IN_TRAIN + overrides, out=tmp_path / "run")


def test_in_training_evaluations_write_the_eval_stages_evidence_in_order(tmp_path, monkeypatch):
    """eval.in_train: miles scores each eval question once before the first update and once after the last, and
    tells the agent neither which; a question's first episode goes to the first evaluation, its second to the
    second, each named as the eval stages name theirs (<question>_<sample>, sample 0). A third is refused, and a
    resumed run, whose train stage lists the last evaluation only, writes there from its first episode."""
    from rft_cookbook.evidence.sink import read_episodes

    class ScriptedClient:
        def __init__(self, **kwargs):
            pass

        async def complete(self, messages, tools, max_tokens):
            return ChatTurn(text="</think>\n\nThe sum is \\boxed{4}.")

    monkeypatch.setattr(agent, "OpenAIChatClient", ScriptedClient)
    monkeypatch.setattr(agent, "TemplateCounter", lambda tokenizer, kwargs: ByteCounter())
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda path: object()))
    monkeypatch.setattr(agent, "_GUARD", [])
    monkeypatch.setattr(agent, "_EVAL_BEGUN", {})
    agent._setup.cache_clear()
    evaluations = [{"label": "baseline", "model": {"id": "m", "revision": "r", "checkpoint": None}},
                   {"label": "step_3", "model": {"id": "m", "revision": "r", "checkpoint": "run/iter_0000002"}}]

    def metadata(name, running):
        config = tmp_path / f"{name}.json"
        config.write_text(json.dumps({"task": "math", "budgets": {"max_turns": 2}, "resources": None,
                                      "tokenizer": "tok", "episode_dir": str(tmp_path / name / "episodes"),
                                      "model": {"id": "m", "revision": "r"},
                                      "tool_parser": "glm47", "served_model": "model", "request_timeout_s": 60,
                                      "evaluations": running, "eval_dir": str(tmp_path / name / "eval")}))
        row = {"id": "q1", "split": "heldout", "messages": [{"role": "user", "content": "What is 2+2?"}],
               "ground_truth": "4", "metadata": {}}
        return {agent.ROW_KEY: row, agent.CONFIG_KEY: str(config), agent.EVAL_KEY: True}

    def written(name, label):
        records, damaged = read_episodes(tmp_path / name / "eval" / label / "episodes")
        assert not damaged
        return [(r.question_id, r.sample_index, r.episode_id, r.model, r.score.value) for r in records]

    fresh = metadata("fresh", evaluations)
    for _ in evaluations:
        assert asyncio.run(agent.run("http://router/sessions/s", None, {}, fresh))[agent.REWARD_KEY] == 1.0
    for evaluation in evaluations:   # flushed as each episode ends: the last ones come just before miles exits
        assert written("fresh", evaluation["label"]) == [("q1", 0, "q1_0", evaluation["model"], 1.0)]
    with pytest.raises(RuntimeError, match="began 3 times"):
        asyncio.run(agent.run("http://router/sessions/s", None, {}, fresh))
    assert not (tmp_path / "fresh" / "episodes").exists()   # no training episode among them

    agent._EVAL_BEGUN.clear()   # a new rollout process
    asyncio.run(agent.run("http://router/sessions/s", None, {}, metadata("resumed", evaluations[1:])))
    assert written("resumed", "step_3") == [("q1", 0, "q1_0", evaluations[1]["model"], 1.0)]
    assert not (tmp_path / "resumed" / "eval" / "baseline").exists()


def _strict(stored, new):
    """miles' strict_message_matches (message_matcher_hub), for a test without miles installed."""
    def value(message, key):
        v = message.get(key)
        v = None if v in (None, "", []) else v
        return [{k: x for k, x in c.items() if k != "index"} for c in v] if key == "tool_calls" and v else v
    return all(value(stored, k) == value(new, k) for k in ("role", "content", "reasoning_content", "tool_calls"))


def test_a_replayed_turn_continues_its_session_as_one_lineage(tmp_path, monkeypatch):
    """The harness replays a turn as it read it (reasoning split off, unanswered calls left out):
    miles' strict matcher would branch the session there, rft_miles.session accepts it."""
    import sys
    import types

    from rft_cookbook.agent.policy import ParsedCall
    from rft_miles import session

    try:
        from miles.utils.chat_template_utils.message_matcher_hub import strict_message_matches as strict
    except ImportError:
        hub = types.ModuleType("miles.utils.chat_template_utils.message_matcher_hub")
        hub.strict_message_matches = strict = _strict
        for name in ("miles", "miles.utils", "miles.utils.chat_template_utils"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, hub.__name__, hub)
    raw = "I add them.</think>\n\nTwo calls."
    stored = {"role": "assistant", "content": raw, "tool_calls": [   # SGLang's message, no reasoning parser
        {"id": "call_a", "index": 0, "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'}},
        {"id": "call_b", "index": 1, "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "2*2"}'}}]}
    replays = []

    class SessionServer:
        def __init__(self, **kwargs):
            pass

        async def complete(self, messages, tools, max_tokens):
            if len(messages) == 2:
                calls = [ParsedCall(c["function"]["name"], c["function"]["arguments"], c["id"]) for c in stored["tool_calls"]]
                return ChatTurn(text=raw, tool_calls=calls)
            replays.append(messages[2])
            return ChatTurn(text="</think>\n\nThe sum is \\boxed{4}.")

    monkeypatch.setattr(agent, "OpenAIChatClient", SessionServer)
    monkeypatch.setattr(agent, "TemplateCounter", lambda tokenizer, kwargs: ByteCounter())
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda path: object()))
    agent._setup.cache_clear()
    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"task": "math", "budgets": {"max_turns": 3}, "resources": None, "tokenizer": "tok",
                                  "episode_dir": None, "model": {"id": "m"}, "tool_parser": "qwen3_coder",
                                  "served_model": "model", "request_timeout_s": 60}))
    row = {"id": "q1", "split": "train", "messages": [{"role": "user", "content": "What is 2+2?"}],
           "ground_truth": "4", "metadata": {}}
    result = asyncio.run(agent.run("http://router/sessions/s1", None, {}, {agent.ROW_KEY: row, agent.CONFIG_KEY: str(config)}))
    assert result[agent.REWARD_KEY] == 1.0
    replayed, = replays
    assert replayed["reasoning_content"] == "I add them." and [c["id"] for c in replayed["tool_calls"]] == ["call_a"]
    assert not strict(stored, replayed) and session.matches(stored, replayed)
    # anything else the replay changes is another history
    assert not session.matches(stored, {**replayed, "content": "One call."})
    assert not session.matches(stored, {**replayed, "tool_calls": [{**replayed["tool_calls"][0], "id": "call_c"}]})
    assert not session.matches(stored, {**replayed, "tool_calls": stored["tool_calls"][::-1]})
    assert not session.matches({"role": "tool", "content": "4"}, {"role": "tool", "content": "4.0"})
    # a server that splits the reasoning itself is replayed verbatim
    split = {"role": "assistant", "content": "Two calls.", "reasoning_content": "I add them."}
    assert session.matches(split, dict(split))


def test_an_excluded_episode_has_no_reward_and_a_run_of_them_stops_training(tmp_path, monkeypatch):
    class BrokenServer:
        def __init__(self, **kwargs):
            pass

        async def complete(self, messages, tools, max_tokens):
            raise ConnectionError("engine gone")

    monkeypatch.setattr(agent, "OpenAIChatClient", BrokenServer)
    monkeypatch.setattr(agent, "TemplateCounter", lambda tokenizer, kwargs: ByteCounter())
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda path: object()))
    agent._setup.cache_clear()
    monkeypatch.setattr(agent, "_GUARD", [])
    abort = tmp_path / "train" / "ABORT.json"
    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"task": "math", "budgets": {"max_turns": 2}, "resources": None, "tokenizer": "tok",
                                  "episode_dir": None, "model": {"id": "m"}, "tool_parser": "glm47",
                                  "served_model": "model", "request_timeout_s": 60,
                                  "abort_file": str(abort), "max_consecutive_exclusions": 2}))
    row = {"id": "q1", "split": "train", "messages": [{"role": "user", "content": "What is 2+2?"}],
           "ground_truth": "4", "metadata": {}}
    metadata = {agent.ROW_KEY: row, agent.CONFIG_KEY: str(config)}
    first = asyncio.run(agent.run("http://router/sessions/s1", None, {}, metadata))
    assert first[agent.REWARD_KEY] is None and first["rft_excluded"] == "infra_failure" and not abort.exists()
    asyncio.run(agent.run("http://router/sessions/s2", None, {}, metadata))
    assert "2 episodes were excluded" in json.loads(abort.read_text())["reason"]


def test_an_agent_function_that_cannot_run_counts_as_excluded(tmp_path, monkeypatch):
    def broken(path):
        raise OSError("no tokenizer at tok")

    monkeypatch.setattr(agent, "_setup", broken)
    monkeypatch.setattr(agent, "_GUARD", [])
    abort = tmp_path / "train" / "ABORT.json"
    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"abort_file": str(abort), "max_consecutive_exclusions": 2}))
    metadata = {agent.ROW_KEY: {"id": "q1"}, agent.CONFIG_KEY: str(config)}
    for session in ("s1", "s2"):
        with pytest.raises(OSError):
            asyncio.run(agent.run(f"http://router/sessions/{session}", None, {}, metadata))
    assert "last: OSError: no tokenizer at tok" in json.loads(abort.read_text())["reason"]


def test_the_save_hook_keeps_what_the_store_retention_names(tmp_path, capsys):
    save = tmp_path / "checkpoints"
    CheckpointStore(save).set_retention(2)
    for rollout_id in range(4):
        iteration = save / f"iter_{rollout_id:07d}"
        hf = iteration / "hf"
        hf.mkdir(parents=True)
        for name, size in (("__0_0.distcp", 64), ("metadata.json", 2)):
            (iteration / name).write_bytes(b"x" * size)
        (hf / "config.json").write_text("{}")
        (hf / "model.safetensors").write_bytes(b"w" * 8)
        checkpoint.publish(SimpleNamespace(save=str(save)), rollout_id, str(iteration), str(hf))
    assert [p.name for p in CheckpointStore(save).list()] == ["iter_0000002", "iter_0000003"]
    assert "deleted steps [2]" in capsys.readouterr().out


def test_a_megatron_save_is_published_in_place(tmp_path, capsys):
    save = tmp_path / "checkpoints"
    iteration = save / "iter_0000001"
    iteration.mkdir(parents=True)
    for name, size in (("__0_0.distcp", 64), ("common.pt", 8), (".metadata", 4), ("metadata.json", 2)):
        (iteration / name).write_bytes(b"x" * size)
    (save / "latest_checkpointed_iteration.txt").write_text("1")
    checkpoint.publish(SimpleNamespace(save=str(save)), 1, str(iteration), None)
    latest = CheckpointStore(save).latest()
    assert (latest.step, latest.name, latest.location) == (2, "iter_0000001", str(iteration))
    assert {f["path"] for f in latest.manifest["files"]} == {"__0_0.distcp", "common.pt", ".metadata", "metadata.json"}
    assert "published iter_0000001 (step 2)" in capsys.readouterr().out
    unfinished = save / "iter_0000003"
    unfinished.mkdir()
    with pytest.raises(RuntimeError, match="completion marker"):
        checkpoint.publish(SimpleNamespace(save=str(save)), 3, str(unfinished), None)


@pytest.mark.parametrize("ref", sorted(str(p.parent.relative_to(recipes_root()))
                                       for p in recipes_root().glob("*/miles/*/recipe.yaml")))
def test_the_checked_in_jobs_match_the_recipe(ref):
    recipe = load_recipe(ref)
    jobs = ROOT / ref / "jobs"
    assert sorted(p.stem for p in jobs.glob("*.yaml")) == sorted(recipe["stages"])
    for stage in recipe["stages"]:
        path = jobs / f"{stage}.yaml"
        job, expected = yaml.safe_load(path.read_text()), stage_job(recipe, stage)
        assert job["command"] == f"bash ${{CODE_SOURCE_PATH}}/{LAUNCHER} {stage}"
        env = job["env_variables"]
        assert env["RFT_RECIPE"] == ref and all(env[name].startswith("<") for name in JOB_ENV)
        assert job["environment"] == {"unity_catalog_image": expected["image"]}, stage
        code = job["code_source"]   # `databricks air`: the code's root, relative to the job's directory
        assert (path.parent / code["root_path"]).resolve() == ROOT.parent
        assert code["include_paths"] == SNAPSHOT_PATHS
        assert job["compute"] == {"num_accelerators": expected["gpus"], "accelerator_type": expected["accelerator"]}, stage
        assert job["timeout_minutes"] == expected["timeout_minutes"] and job["max_retries"] == 0, stage
        # B300 nodes have no /local_disk0: their scratch moves to /tmp; H100 nodes keep it there
        if expected["accelerator"] == "GPU_8xB300":
            assert env.get("RFT_LOCAL_ROOT") == "/tmp/rft", stage
        elif expected["accelerator"] == "GPU_8xH100":
            assert "RFT_LOCAL_ROOT" not in env, stage


def test_every_job_drops_the_fips_variable_before_python_starts():
    """Mooncake's bundled OpenSSL 1.1.1k (imported by miles.utils.object_store) aborts the process when
    the AI Runtime base's OPENSSL_FORCE_FIPS_MODE is set at all: node.sh unsets it first."""
    script = (ROOT.parent / LAUNCHER).read_text()
    first_python = min(p for p in (script.find(t) for t in ('"${PY}"', "python", "exec ")) if p >= 0)
    assert -1 < script.find("unset OPENSSL_FORCE_FIPS_MODE") < first_python


def test_the_image_applies_the_sglang_patch_its_lock_names():
    """The SGLang patch (Inkling 2 Small) is the one sglang.lock.json hashes, the Dockerfile applies it
    to the commit the lock names, and it changes Python only: the reference's compiled extensions stay."""
    import hashlib
    import re

    image = ROOT.parent / "frameworks" / "miles" / "image"
    lock = json.loads((image / "sglang.lock.json").read_text())
    patch = (image / lock["patch"]).read_bytes()
    assert hashlib.sha256(patch).hexdigest() == lock["patch_sha256"]
    dockerfile, build = (image / "Dockerfile").read_text(), (image / "build.sh").read_text()
    assert f"COPY image/{lock['patch']} /tmp/{lock['patch']}" in dockerfile
    assert '"$(git -C /sgl-workspace/sglang rev-parse HEAD)" = "${SGLANG_COMMIT}"' in dockerfile
    assert "--build-arg SGLANG_COMMIT=" in build and "sglang.lock.json" in build
    # a fork's miles pin: the reference image was built from the upstream commit the fork is built on
    assert "l.get('reference_commit', l['commit'])" in build and "--build-arg MILES_COMMIT=" in build
    paths = re.findall(rb"^diff --git a/(\S+) b/", patch, re.M)
    assert paths and all(p.startswith(b"python/sglang/") or p == b"python/pyproject.toml" for p in paths)


def test_a_stage_job_takes_the_compute_its_stage_needs():
    recipe = load_recipe(QWEN)
    train, stage, evaluate, judge = (stage_job(recipe, s) for s in ("train", "stage_model", "eval", "stage_judge"))
    assert (train["gpus"], train["accelerator"], train["image"]) == (16, "GPU_8xH100", "<miles-image>")
    assert train["timeout_minutes"] == 1080 and stage["timeout_minutes"] == 240
    assert (evaluate["gpus"], evaluate["accelerator"], evaluate["image"]) == (8, "GPU_8xH100", "<verl-image>")
    assert (judge["gpus"], judge["accelerator"], judge["timeout_minutes"]) == (1, "GPU_1xA10", 60)
    full = load_recipe(RECIPE)
    assert stage_job(full, "train")["gpus"] == 32 and stage_job(full, "stage_model")["gpus"] == 8


def test_on_several_nodes_node_0_runs_miles_on_the_cluster_and_the_others_join(tmp_path, monkeypatch):
    from rft_cookbook.air import cluster
    from rft_miles import launch

    out = resolve_run(RECIPE, site={"volume_root": str(tmp_path / "vol")}, run_id="glm-full-02",
                      overrides=["checkpoint.keep=2"], out=tmp_path / "run")
    recipe, paths = launch._load(out)
    retention = lambda: CheckpointStore(paths["checkpoints"]).retention()   # noqa: E731
    calls = []
    monkeypatch.setattr(launch, "_copy_dir", lambda source, target: calls.append(("copy", target)))
    monkeypatch.setattr(launch, "_agent_inputs", lambda recipe, paths, **_: 7)
    monkeypatch.setattr(launch, "_run_miles", lambda *args: calls.append(("miles", os.environ.get("MILES_SCRIPT_EXTERNAL_RAY"))))
    monkeypatch.setattr(cluster, "run_head", lambda nodes, gpus, rendezvous, body: (calls.append(("head", gpus)), body()))
    monkeypatch.setattr(cluster, "run_worker", lambda nodes, gpus, rendezvous: calls.append(("worker", nodes.rank)))
    monkeypatch.delenv("MILES_SCRIPT_EXTERNAL_RAY", raising=False)
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
    monkeypatch.setenv("NUM_NODES", "2")
    with pytest.raises(SystemExit, match="trains on 4 nodes, the job has 2"):
        launch.train(recipe, paths, out)
    monkeypatch.setenv("NUM_NODES", "4")
    monkeypatch.setenv("POD_RANK", "2")
    launch.train(recipe, paths, out)
    assert calls == [("copy", paths["local_hf"]), ("copy", paths["local_megatron"]), ("worker", 2)]
    assert retention() is None   # every node runs the stage at once: node 0 alone writes to the volume
    calls.clear()
    monkeypatch.setenv("POD_RANK", "0")
    launch.train(recipe, paths, out)
    assert calls[-2:] == [("head", 8), ("miles", "1")]   # miles submits to the cookbook's Ray cluster
    assert retention() == 2


def test_a_model_copies_to_local_disk_whole_or_not_at_all(tmp_path, monkeypatch):
    """The stages copy the model and its conversion to node-local disk file by file in parallel; the copy is
    named the target only once every file landed, and a node that has it copies nothing again."""
    import shutil

    from rft_miles import launch

    source = tmp_path / "volume" / "model"
    for rel, data in {"config.json": b"{}", "iter_0000000/__0_0.distcp": b"a" * 64,
                      "iter_0000000/__1_0.distcp": b"b" * 32, "tokenizer/vocab.json": b"v"}.items():
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        (source / rel).write_bytes(data)
    (source / "empty").mkdir()
    target = tmp_path / "local" / "model"
    target.parent.mkdir()
    launch._copy_dir(str(source), str(target))
    copied = {p.relative_to(target).as_posix(): p.read_bytes() for p in target.rglob("*") if p.is_file()}
    assert copied == {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert (target / "empty").is_dir() and not (tmp_path / "local" / "model.partial").exists()
    monkeypatch.setattr(shutil, "copy2", lambda *a, **k: pytest.fail("copied again"))
    launch._copy_dir(str(source), str(target))   # already there

    def fail_one(src, dst):
        if Path(src).name == "__1_0.distcp":
            raise OSError("volume read failed")
        return shutil.copyfile(src, dst)

    monkeypatch.setattr(shutil, "copy2", fail_one)
    with pytest.raises(OSError, match="volume read failed"):
        launch._copy_dir(str(source), str(tmp_path / "local" / "other"))
    assert not (tmp_path / "local" / "other").exists()
