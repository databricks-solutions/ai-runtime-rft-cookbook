"""Publish every miles (Megatron) checkpoint through the cookbook's CheckpointStore, as a post-save hook.

    --custom-megatron-post-save-hook-path rft_miles.checkpoint.publish

miles calls the hook on rank 0 with the save's `iter_<rollout_id>` directory. Where `--save` is the store
(`checkpoint.location: volume`), the bundle is published in place. A node-local save (`checkpoint.location:
local`, LoRA runs) is first copied into the store from every node. A failed publish stops the run.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from rft_cookbook.checkpoints import Artifact, CheckpointBundle, CheckpointStore

MARKER = "metadata.json"   # a Megatron save's completion marker
ADAPTER = "adapter"   # a LoRA save: iter_<rollout_id>/adapter
ADAPTER_MARKER = "adapter_parametrization.json"
STORE_FILE = "RFT_STORE.json"   # in a node-local --save: the store its saves are published to
ROLLOUT_STATE = "rollout"   # miles' rollout-side state of rollout N: <save>/rollout/<N>


def megatron_bundle(checkpoint_dir: str, rollout_id: int, hf_checkpoint_dir: str | None, *,
                    adapter: bool | None = None) -> CheckpointBundle:
    """adapter: whether the save is a LoRA adapter's; by default, whether it has an adapter directory."""
    root = Path(checkpoint_dir)
    hf = Path(hf_checkpoint_dir) if hf_checkpoint_dir else None
    hf_path = str(hf.relative_to(root)) if hf and hf.is_relative_to(root) else None
    if (root / ADAPTER).is_dir() if adapter is None else adapter:
        artifacts = [Artifact("adapter", ADAPTER, marker=ADAPTER_MARKER)]
        resumes = ["adapter", "optimizer", "scheduler"]
    else:
        artifacts, resumes = [Artifact("model", ".", marker=MARKER)], ["model", "optimizer", "rng"]
    return CheckpointBundle(framework="miles", name=root.name, step=int(rollout_id) + 1, root=str(root),
                            artifacts=artifacts, resumes=resumes, hf_path=hf_path,
                            metadata={"rollout_id": int(rollout_id), "hf_checkpoint_dir": hf_checkpoint_dir})


def store_target(save: str | Path) -> dict | None:
    """Where a node-local --save publishes (`RFT_STORE.json`); None when --save is the store."""
    path = Path(save) / STORE_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def write_store_target(save: str | Path, store: str, *, hash_files: bool) -> None:
    Path(save).mkdir(parents=True, exist_ok=True)
    (Path(save) / STORE_FILE).write_text(json.dumps({"store": store, "hash_files": bool(hash_files)}))


def publish(args, rollout_id: int, checkpoint_dir: str, hf_checkpoint_dir: str | None) -> None:
    save = Path(checkpoint_dir).parent   # iter_<rollout_id> sits directly under --save
    name = Path(checkpoint_dir).name
    target = store_target(save)
    if target:
        store = CheckpointStore(target["store"], hash_files=bool(target.get("hash_files")))
        destination = store.root / name
        shutil.rmtree(destination, ignore_errors=True)   # an earlier, unfinished copy
        shutil.rmtree(store.root / ROLLOUT_STATE / str(rollout_id), ignore_errors=True)
        # the rollout state first: the bundle's completion marker then vouches for both
        on_every_node(_copy_node_save, str(save), name, _committed_adapter(save / name), str(store.root),
                      int(rollout_id))
        if not (store.root / ROLLOUT_STATE / str(rollout_id)).is_dir():
            raise RuntimeError(f"rft: miles saved no rollout-side state at {save / ROLLOUT_STATE / str(rollout_id)} "
                               "on any node; a resume could not continue the data")
        local = save / name / ADAPTER   # the save's kind, from rank 0's node (a symlink once committed)
        bundle = megatron_bundle(str(destination), rollout_id, hf_checkpoint_dir,   # published in place
                                 adapter=local.is_dir() or local.is_symlink())
    else:
        store = CheckpointStore(save, hash_files=False)
        bundle = megatron_bundle(checkpoint_dir, rollout_id, hf_checkpoint_dir)
    result = store.publish(bundle)
    if result.status != "published":
        raise RuntimeError(f"rft: publishing {bundle.name} failed: {result.reason}")
    print(f"[rft] published {bundle.name} (step {bundle.step}): {result.files} files, "
          f"{result.bytes / 1e9:.1f} GB in {result.seconds:.0f} s", flush=True)
    if result.hf_problems:
        print(f"[rft] {bundle.name}: its Hugging Face weights are incomplete: {'; '.join(result.hf_problems)}",
              flush=True)
    if target:
        on_every_node(_keep_newest_local, str(save), name, int(rollout_id))
    keep = store.retention()
    if keep:
        deleted = store.retain(keep)
        if deleted:
            print(f"[rft] checkpoint retention: deleted steps {deleted}", flush=True)


def on_every_node(fn, *args) -> list:
    """fn(*args) once on every GPU node of the Ray cluster miles runs in, in parallel; without Ray, here."""
    try:
        import ray
    except ImportError:   # outside miles' environment (the adapter's own tests)
        return [fn(*args)]
    if not ray.is_initialized():
        return [fn(*args)]
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    nodes = [n["NodeID"] for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]
    task = ray.remote(num_cpus=0)(fn)   # no CPU: the trainer's actors hold them all
    return ray.get([task.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)).remote(*args)
                    for node in nodes])


def _committed_adapter(root: Path) -> str | None:
    """The physical directory miles' `adapter` symlink names (`.adapter.<commit_id>`), on the committer's node."""
    link = root / ADAPTER
    return os.readlink(link) if link.is_symlink() else None


def _copy_node_save(save: str, name: str, adapter: str | None, store: str, rollout_id: int) -> int:
    """Copy what this node holds of save `name` into the store: every file of the save, the committed adapter
    directory as `adapter/`, and the rollout-side state if this node has it. Files are each rank's own or
    rank 0's, so nodes never write the same file. Returns the number of files."""
    source, target, count = Path(save) / name, Path(store) / name, 0
    for directory, dirs, files in os.walk(source):   # links are not followed: `adapter` is one
        relative = Path(directory).relative_to(source)
        top = relative.parts[0] if relative.parts else None
        if top is None:
            # miles' other internal entries: staging links, retired or uncommitted adapter directories
            dirs[:] = [d for d in dirs if d == adapter or not d.startswith(".")]
            files = [f for f in files if not f.startswith(".")]
        elif adapter and top == adapter:
            relative = Path(ADAPTER, *relative.parts[1:])
        (target / relative).mkdir(parents=True, exist_ok=True)   # an empty directory too: a save's layout
        for file in files:
            path = Path(directory) / file
            if not path.is_symlink():
                _copy_file(path, target / relative / file)
                count += 1
    state = Path(save) / ROLLOUT_STATE / str(rollout_id)
    if state.is_dir():
        (Path(store) / ROLLOUT_STATE / str(rollout_id)).mkdir(parents=True, exist_ok=True)
        for path in sorted(p for p in state.rglob("*") if p.is_file()):
            _copy_file(path, Path(store) / ROLLOUT_STATE / str(rollout_id) / path.relative_to(state))
            count += 1
    return count


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)   # file by file: a volume renames files only


def _keep_newest_local(save: str | Path, name: str, rollout_id: int) -> None:
    """Delete the node-local saves the store now holds a newer copy of."""
    save = Path(save)
    for old in save.glob("iter_*"):
        if old.name != name and old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
    for old in (save / ROLLOUT_STATE).glob("*"):
        if old.name != str(rollout_id) and old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
