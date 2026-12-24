"""Run one stage of a miles run inside an AI Runtime job (see launch/node.sh).

    python -m rft_miles.launch <stage>

The job says which recipe and run (rft_cookbook.air.jobs.from_job_env); the launcher resolves the
recipe from the code snapshot (rft_miles.render) and runs the stage. Upstream miles is the
checkout node.sh installed (`$RFT_MILES_SRC`).

Stages:
  prep         the task's rows on the volume (shared with every framework: same data, same key)
  stage_model  the model's Hugging Face weights on the volume, and their Megatron torch_dist
               conversion by upstream's converter (`<model_dir>-megatron/<megatron_type>_torch_dist`)
  train        the model's launcher with the cookbook's hooks (rft_miles.render); it starts Ray
               and runs miles until `train.num_rollout` rollouts are trained. It resumes from the
               newest published checkpoint of the run: `--load` for a full model, the restored
               adapter for a LoRA run (`--lora-adapter-path`). A task with its own tools runs
               them in a node-local tool service on every node for the length of the stage.
  stage_judge, calibrate, baseline_eval, export, eval, compare
               as for every framework (rft_cookbook.air.stages): evaluation serves the exported
               checkpoint with vLLM from the verl image, so these jobs install no miles.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from rft_cookbook.air.stages import (baseline_eval, calibrate, compare, eval_, export, prepare_data, run_until_abort,
                                     stage_judge, start_resources, task_resources, write_receipt)
from rft_cookbook.checkpoints import CheckpointStore
from rft_miles.agent import CONFIG_KEY, EVAL_KEY, ROW_KEY
from rft_miles.checkpoint import ADAPTER, ROLLOUT_STATE, write_store_target
from rft_miles.render import GPUS_PER_NODE, checkpoint_location, launcher_path, lora_rank

MEGATRON = "/root/Megatron-LM"   # where the miles image keeps Megatron-LM


def _load(rendered: Path):
    return yaml.safe_load((rendered / "recipe.yaml").read_text()), json.loads((rendered / "plan.json").read_text())


def _write(path: str | Path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, sort_keys=True, default=str))


def _src() -> Path:
    return Path(os.environ.get("RFT_MILES_SRC") or sys.exit("RFT_MILES_SRC is not set: run through launch/node.sh"))


def _model_launcher(recipe):
    """The model's launcher (upstream's, e.g. scripts/run_glm5_3_flash.py, or the cookbook's own), imported."""
    path = launcher_path(recipe, _src())
    spec = importlib.util.spec_from_file_location("rft_miles_model_launcher", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # its dataclasses resolve their annotations through it
    spec.loader.exec_module(module)
    return module


# Copies from the volume run in parallel: one stream reads far more slowly than many.
COPY_THREADS = 16


def _copy_dir(source: str, target: str) -> None:
    if Path(target).is_dir():
        return
    partial = Path(f"{target}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    started = time.monotonic()
    files = []
    for root, _dirs, names in os.walk(source, followlinks=True):   # as copytree: linked contents are copied
        out = partial / Path(root).relative_to(source)
        out.mkdir(parents=True, exist_ok=True)
        files += [(Path(root) / name, out / name) for name in names]
    with ThreadPoolExecutor(COPY_THREADS) as pool:
        for _ in pool.map(lambda pair: shutil.copy2(*pair), files):   # a failed copy raises here
            pass
    partial.rename(target)
    print(f"[launch] copied {source} -> {target} in {time.monotonic() - started:.0f} s", flush=True)


def _check_sglang_serves(recipe, stage: str) -> None:
    """`model.sglang_module` is in the image: checked before a stage downloads or copies the model,
    which takes hours for a large one."""
    module = recipe["model"].get("sglang_module")
    if not module:
        return
    try:
        found = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:   # a parent package is missing too
        found = False
    if not found:
        raise SystemExit(f"[{stage}] this image's SGLang has no {module}, so it cannot run {recipe['model']['id']}: "
                         "build the miles image from a reference image whose SGLang has it "
                         "(frameworks/miles/README.md)")


def prep(recipe, paths, rendered) -> None:
    print(f"[prep] data ready in {prepare_data(recipe, paths)}")


def stage_model(recipe, paths, rendered) -> None:
    """Download the model and convert it to torch_dist, on `compute.stage_nodes` nodes when its weights need them."""
    _check_sglang_serves(recipe, "stage_model")
    count = int(recipe["compute"].get("stage_nodes") or 1)
    if count == 1:
        _stage_and_convert(recipe, paths, 1)
        return
    from rft_cookbook.air import cluster

    nodes = cluster.Nodes.from_env()
    if nodes.count != count:
        raise SystemExit(f"the recipe converts on {count} nodes (compute.stage_nodes), the job has {nodes.count}")
    gpus = GPUS_PER_NODE[recipe["compute"]["accelerator"]]
    rendezvous = nodes.rendezvous(Path(paths["run_dir"]) / "stage_model" / "cluster")
    if nodes.rank == 0:
        os.environ["MILES_SCRIPT_EXTERNAL_RAY"] = "1"   # miles runs the conversion on this cluster
        cluster.run_head(nodes, gpus, rendezvous, lambda: _stage_and_convert(recipe, paths, count))
    else:
        cluster.run_worker(nodes, gpus, rendezvous)


def _stage_and_convert(recipe, paths, num_nodes: int) -> None:
    from rft_cookbook.air.stage_model import stage

    model = recipe["model"]
    stage(model["id"], model["revision"], paths["model_dir"])
    if source := model.get("processor_from"):
        stage(source["id"], source["revision"], paths["processor_dir"], tokenizer_only=True)
        missing = [name for name in source["files"] if not (Path(paths["processor_dir"]) / name).is_file()]
        if missing:
            raise SystemExit(f"[stage_model] {source['id']}@{source['revision'][:12]} has no {', '.join(missing)}")
    kind = model["megatron_type"]
    target = Path(paths["megatron_dir"]) / f"{kind}_torch_dist"
    if (target / "latest_checkpointed_iteration.txt").is_file():
        print(f"[stage_model] {target} is converted")
        return
    os.environ.update({"CONVERT_KEEP_PP1": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1"})
    gpus = GPUS_PER_NODE[recipe["compute"]["accelerator"]]
    if num_nodes == 1:
        scratch = Path(paths["local_dir"]) / "convert"
        _convert(recipe, paths, scratch, gpus, 1)
        _copy_dir(str(scratch / f"{kind}_torch_dist"), str(target))
    else:
        # Every rank writes its own shards from its own node, so straight into the volume they share (which
        # renames no directories). Megatron writes latest_checkpointed_iteration.txt last: until then the
        # conversion counts as unfinished and the next stage_model redoes it.
        shutil.rmtree(target, ignore_errors=True)
        _convert(recipe, paths, Path(paths["megatron_dir"]), gpus, num_nodes)
    print(f"[stage_model] converted {model['id']}@{model['revision'][:12]} -> {target}")


def _convert(recipe, paths, out: Path, gpus: int, num_nodes: int) -> None:
    """miles' HF -> torch_dist conversion into out/<megatron_type>_torch_dist, on num_nodes nodes."""
    model, kind = recipe["model"], recipe["model"]["megatron_type"]
    script = _model_launcher(recipe).ScriptArgs(model_name=model["model_name"], ckpt_dir=str(out), num_nodes=num_nodes,
                                                    num_gpus_per_node=gpus, hf_checkpoint=paths["model_dir"])
    script.create_backend().convert_checkpoint(
        model_name=kind, megatron_model_type=kind, num_gpus_per_node=gpus, dir_dst=str(out),
        hf_checkpoint=paths["model_dir"], megatron_path=MEGATRON, extra_args=model.get("convert_args", ""),
        multinode=num_nodes > 1, num_nodes=num_nodes)


def _agent_inputs(recipe, paths, *, resumed: bool = False) -> int:
    """The run's agent settings and prompt rows (node-local: one node, read by the rollout process)."""
    from rft_cookbook.agent.harness import initial_messages
    from rft_cookbook.tasks import load_task

    model = recipe["model"]
    evaluations = _in_train_evaluations(recipe, paths)
    # a resumed run does not evaluate its starting weights again: it runs the last evaluation only (_run_miles)
    running = (evaluations[1:] if resumed else evaluations) if evaluations else None
    _write(paths["agent_config"], {
        # eval.in_train: the evaluations miles runs in this process, in order, and where their evidence goes
        "evaluations": running, "eval_dir": paths["eval_dir"],
        # one rollout process runs every episode (inline): the judge's concurrency is the run's
        "task": recipe["task"], "budgets": dict(recipe.get("agent") or {}), "resources": task_resources(recipe, paths),
        "abort_file": paths["abort_file"],
        "max_consecutive_exclusions": int(recipe["train"].get("max_consecutive_exclusions") or 0),
        "judge_outage_wait_s": float(recipe["train"].get("judge_outage_wait_s", 1800)),
        "tokenizer": paths["local_hf"], "chat_template_kwargs": model.get("chat_template_kwargs") or {},
        "episode_dir": f"{paths['episodes']}/train", "model": {"id": model["id"], "revision": model["revision"]},
        "tool_parser": model["tool_parser"], "served_model": "model",
        "request_timeout_s": float((recipe.get("rollout") or {}).get("request_timeout_s", 600))})
    task = load_task(recipe["task"], **(recipe.get("agent") or {}))
    rows = [json.loads(line) for line in Path(paths["train_rows"]).read_text().splitlines() if line.strip()]
    with open(paths["prompts"], "w") as out:
        for row in rows:
            out.write(json.dumps({"prompt": initial_messages(task, row), "label": row["ground_truth"],
                                  "metadata": {ROW_KEY: row, CONFIG_KEY: paths["agent_config"]}}) + "\n")
    if evaluations:
        _eval_inputs(recipe, paths, task, evaluations, running)
    return len(rows)


def _in_train_evaluations(recipe, paths) -> list[dict] | None:
    """eval.in_train: miles evaluates before the first update and after the last. Each evaluation's label and
    model identity are the eval stages' (baseline; step_<n> naming the run's published checkpoint of that step)."""
    if not (recipe.get("eval") or {}).get("in_train"):
        return None
    model, steps = recipe["model"], int(recipe["train"]["num_rollout"])
    base = {"id": model["id"], "revision": model["revision"]}
    # miles publishes the save after update n as iter_<n - 1>, the rollout it trained on
    return [{"label": "baseline", "model": {**base, "checkpoint": None}},
            {"label": f"step_{steps}", "model": {**base, "checkpoint": f"{paths['run_id']}/iter_{steps - 1:07d}"}}]


def _eval_inputs(recipe, paths, task, evaluations, running) -> None:
    """The eval rows as miles' eval prompts, and on node 0 each evaluation's plan, in the layout the eval
    stages write (rft_cookbook.eval.run): compare pairs the two as it pairs those. A plan already there must be
    the same one. An evaluation this process runs (`running`) starts without an earlier attempt's episodes,
    which move aside as the eval stages move theirs; one it does not run keeps them."""
    from rft_cookbook.agent.harness import initial_messages
    from rft_cookbook.data import file_sha256, read_rows

    rows = list(read_rows(Path(paths["eval_rows"])))
    with open(paths["eval_prompts"], "w") as out:
        for row in rows:
            out.write(json.dumps({"prompt": initial_messages(task, row), "label": row["ground_truth"],
                                  "metadata": {ROW_KEY: row, CONFIG_KEY: paths["agent_config"],
                                               EVAL_KEY: True}}) + "\n")
    if os.environ.get("NODE_RANK", "0") != "0":   # a file on the volume takes one writer
        return
    ev, model = recipe["eval"], recipe["model"]
    for evaluation in evaluations:
        plan = {"task": task.name, "task_version": task.version, "rows": paths["eval_rows"],
                "rows_sha256": file_sha256(Path(paths["eval_rows"])), "samples": int(ev["samples"]),
                "ids": [r["id"] for r in rows], "model": evaluation["model"],
                "sampling": {"temperature": float(ev["temperature"]), "top_p": float(ev["top_p"]),
                             "top_k": int(ev.get("top_k", -1)), "seed": None, "seeds": "the training engines' own"},
                "serving": {"engine": "sglang, in training (miles --eval-interval)",
                            "tool_parser": model["tool_parser"],
                            "reasoning_parser": model.get("reasoning_parser"),
                            "chat_template_kwargs": model.get("chat_template_kwargs") or {}},
                "schema_view": "full", "settings": task.settings()}
        out_dir = Path(paths["eval_dir"]) / evaluation["label"]
        existing = out_dir / "plan.json"
        if existing.exists() and json.loads(existing.read_text()) != plan:
            raise SystemExit(f"{out_dir} holds a different evaluation plan")
        chunks = sorted((out_dir / "episodes").glob("*.jsonl"))
        if evaluation in running and chunks:
            archive = out_dir / "attempts" / str(time.time_ns())
            (archive / "episodes").mkdir(parents=True)
            for chunk in chunks:   # file by file: the volume renames files, not every directory operation
                chunk.rename(archive / "episodes" / chunk.name)
            print(f"[train] moved {len(chunks)} episode files of an earlier {evaluation['label']} attempt to {archive}",
                  flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        existing.write_text(json.dumps(plan, indent=1, sort_keys=True))


def _add_processor_files(recipe, paths) -> None:
    """Copy model.processor_from's files into the node-local copy of the model; the staged copy on
    the volume stays the checkpoint as published."""
    source = recipe["model"].get("processor_from") or {}
    for name in source.get("files", []):
        target = Path(paths["local_hf"]) / name
        if not target.exists():
            shutil.copyfile(Path(paths["processor_dir"]) / name, target)
            print(f"[train] {name} from {source['id']}@{source['revision'][:12]}", flush=True)


def train(recipe, paths, rendered) -> None:
    """Every node copies the model to local disk and writes the agent inputs (Ray places the
    rollout and the engines on any node); on several nodes, node 0 then runs miles on a Ray
    cluster of all of them (rft_cookbook.air.cluster) and the others serve as its workers."""
    from rft_cookbook.air import cluster
    from rft_cookbook.air.stage_model import free_gb
    from rft_cookbook.tools import service

    _check_sglang_serves(recipe, "train")
    nodes = cluster.Nodes.from_env()
    if nodes.count != int(recipe["compute"]["nodes"]):
        raise SystemExit(f"the recipe trains on {recipe['compute']['nodes']} nodes, the job has {nodes.count}")
    store = CheckpointStore(paths["checkpoints"], hash_files=False)
    latest, total = store.latest(), int(recipe["train"]["num_rollout"])
    if nodes.rank == 0:   # a file on the volume takes one writer; the save hook applies it
        store.set_retention((recipe.get("checkpoint") or {}).get("keep"))
    if latest is not None and latest.step >= total:
        print(f"[train] {latest.name} already reaches train.num_rollout; nothing to train")
        return
    if checkpoint_location(recipe) == "local":   # miles saves on this node; the save hook publishes each save
        write_store_target(paths["local_checkpoints"], paths["checkpoints"],
                           hash_files=bool((recipe.get("checkpoint") or {}).get("hash_files")))
    print(f"[train] node {nodes.rank}/{nodes.count}: {free_gb(paths['local_dir']):.0f} GiB free in {paths['local_dir']}",
          flush=True)
    _copy_dir(paths["model_dir"], paths["local_hf"])
    _add_processor_files(recipe, paths)
    _copy_dir(paths["megatron_dir"], paths["local_megatron"])
    rows = _agent_inputs(recipe, paths, resumed=latest is not None)
    # every rank loads its own adapter shards from its node's disk: each node restores the whole bundle
    adapter = _restore_adapter(store, latest, paths) if lora_rank(recipe) and latest is not None else None
    resources = task_resources(recipe, paths)
    process = start_resources(recipe, paths, resources)
    try:
        run = lambda: _run_miles(recipe, paths, rendered, latest, total, rows, adapter)   # noqa: E731
        if nodes.count == 1:
            run()
            return
        rendezvous = nodes.rendezvous(Path(paths["run_dir"]) / "train" / "cluster")
        per_node = GPUS_PER_NODE[recipe["compute"]["accelerator"]]
        if nodes.rank == 0:
            os.environ["MILES_SCRIPT_EXTERNAL_RAY"] = "1"   # miles submits to this cluster instead of starting its own
            cluster.run_head(nodes, per_node, rendezvous, run)
        else:
            cluster.run_worker(nodes, per_node, rendezvous)
    finally:
        if process:
            service.stop(process, paths["run_id"])


def _restore_adapter(store: CheckpointStore, latest, paths) -> str:
    """The newest published adapter, restored to local disk with its rollout-side state beside it, where
    miles looks for that state on a resume (`<root>/iter_N/adapter` and `<root>/rollout/N`)."""
    root = Path(paths["resume_dir"])
    shutil.rmtree(root, ignore_errors=True)
    bundle = store.restore(latest, root)
    rollout_id = str(latest.manifest["bundle"]["metadata"]["rollout_id"])
    state = Path(paths["checkpoints"]) / ROLLOUT_STATE / rollout_id
    if not state.is_dir():
        raise SystemExit(f"[train] {latest.name} has no rollout-side state at {state}; it cannot be resumed")
    shutil.copytree(state, root / ROLLOUT_STATE / rollout_id)
    return str(bundle / ADAPTER)


def _run_miles(recipe, paths, rendered, latest, total: int, rows: int, adapter: str | None) -> None:
    store = CheckpointStore(paths["checkpoints"], hash_files=False)
    launcher = json.loads((rendered / "miles.json").read_text())
    extra = list(launcher["extra_args"])
    if adapter is not None:   # the frozen base loads as usual; the adapter resumes
        extra += ["--lora-adapter-path", adapter]
    if latest is not None and (recipe.get("eval") or {}).get("in_train"):
        # miles would evaluate the resumed weights first, and the agent would file that under the last evaluation
        extra.append("--skip-eval-before-train")
    # the launcher is a one-command typer app: its options follow the script, with no command name
    command = [sys.executable, str(launcher_path(recipe, _src())), *launcher["options"],
               "--extra-args", shlex.join(extra)]
    _write(Path(paths["run_dir"]) / "train" / f"command-{int(time.time())}.json", command)
    print(f"[train] {rows} prompts; {'resuming from ' + latest.name if latest else 'from the base model'}", flush=True)
    print("[train] " + shlex.join(command), flush=True)
    returncode = run_until_abort(command, Path(paths["abort_file"]), cwd=_src())
    if returncode != 0:
        raise SystemExit(f"[train] miles exited with {returncode}")
    final = store.latest()
    if final is None or final.step < total:
        raise SystemExit(f"[train] miles exited 0 but the newest published checkpoint is {final and final.name}")
    print(f"[train] published {final.name} at {final.location}")

STAGES = {"prep": prep, "stage_model": stage_model, "stage_judge": stage_judge, "calibrate": calibrate,
          "baseline_eval": baseline_eval, "train": train, "export": export, "eval": eval_, "compare": compare}


def main(argv=None) -> int:
    from rft_cookbook.air.jobs import from_job_env
    from rft_miles.render import resolve_run

    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in STAGES:
        print(__doc__)
        return 2
    ref, run_id, site, overrides = from_job_env()
    rendered = resolve_run(ref, site=site, run_id=run_id, overrides=overrides,
                           out=Path(os.environ.get("RFT_RUN_DIR", "/tmp/rft-run")) / run_id)
    print(f"[launch] {argv[0]} of {run_id}: {ref} {' '.join(overrides)}".rstrip(), flush=True)
    recipe, paths = _load(rendered)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    write_receipt(paths, argv[0], overrides)
    STAGES[argv[0]](recipe, paths, rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
