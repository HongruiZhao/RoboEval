"""
# Write the episodes rendered by data_generation/render_demos.py as one LeRobotDataset v3.0.

* Shards: preparing dataset in parallel 
    - Split an episode (a .npz file) into N blocks.
    - Write each block as its own small dataset, all at the same time.
    - Merge them into one dataset with aggregate_datasets

* Cameras, state/action dimensions and their names, the action mode and the fps are taken from the .npz files, 

* Saved to `output_dir` (LeRobot v3.0 layout):
    observation.images.<camera>   video (AV1), one per rendered camera, (H, W, 3)
    observation.state             float32 (D,), names = the .npz state_names
    action                        float32 (D,), names = the .npz action_names
    task                          "<family instruction>; <randomization>", one task per variant, so variants
                                  can be trained separately while task.split("; ")[0] is shared by the family
    meta/roboeval_source.jsonl    one line per episode_index: variant, uuid, seed, source demo, task, length
    meta/roboeval_render.yaml     render_demos.py config used for the episodes (action_mode, cameras, fps, ...)
    meta/roboeval_render_log.jsonl  render_demos.py's render_log.jsonl (which demos were skipped on replay)
    meta/roboeval_convert.yaml    copy of this script's config

* Once the final dataset has every episode and frame, `render_dir` (the .npz files) and `shards_dir` are deleted.

* Usage (from the RoboEval repo root, in an env with lerobot, e.g. `molmoact2`; lerobot must not be installed in the `roboeval` env):
        python data_generation/convert_to_lerobot.py               # data_generation/configs/convert_to_lerobot.yaml
        python data_generation/convert_to_lerobot.py --config path/to/convert_to_lerobot.yaml
"""
import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "convert_to_lerobot.yaml"

INSTRUCTIONS = {
    "LiftPot": "lift the pot off the stove with both hands",
    "LiftTray": "lift the tray with both hands",
    "StackTwoBlocks": "stack one block on top of the other block",
    "VerticalCubeHandover": "pick up the upright cube with the left gripper and hand it over to the right gripper",
    "CubeHandover": "pick up the cube with the left gripper and hand it over to the right gripper",
    "PackBox": "close the lid of the box",
    "PickSingleBookFromTable": "pick up the book from the table",
    "StackSingleBookShelf": "move the book from the counter onto the shelf",
    "RotateValve": "rotate both valves counterclockwise",
}
RANDOMIZATION = {
    "": "no randomization",
    "Position": "position randomization",
    "Orientation": "orientation randomization",
    "PositionAndOrientation": "position and orientation randomization",
    "Obstacle": "obstacle, position and orientation randomization",
}
# Variants whose name has no suffix but which still randomize on reset.
RANDOMIZATION_OVERRIDES = {"VerticalCubeHandover": "position and orientation randomization"}
SEPARATOR = "; "


def instruction_for(variant: str) -> str:
    # Longest family prefix wins, so "VerticalCubeHandover" is not matched as "CubeHandover".
    family = max((f for f in INSTRUCTIONS if variant.startswith(f)), key=len, default=None)
    suffix = variant[len(family) :] if family else None
    if family is None or suffix not in RANDOMIZATION:
        raise KeyError(f"No instruction for task variant {variant!r}")
    return INSTRUCTIONS[family] + SEPARATOR + RANDOMIZATION_OVERRIDES.get(variant, RANDOMIZATION[suffix])


def load_images(z) -> dict:
    return {k[len("image_") :]: z[k] for k in sorted(z.files) if k.startswith("image_")}


def episode_schema(z, images: dict) -> dict:
    """What every episode must share: cameras with their frame shape, state/action names, action mode, fps."""
    return {
        "cameras": {c: tuple(v.shape[1:]) for c, v in images.items()},
        "state_names": [str(n) for n in z["state_names"]],
        "action_names": [str(n) for n in z["action_names"]],
        "action_mode": str(z["action_mode"]),
        "fps": int(z["fps"]),
    }


def features(schema: dict) -> dict:
    feats = {
        f"observation.images.{c}": {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
        for c, shape in schema["cameras"].items()
    }
    feats["observation.state"] = {
        "dtype": "float32", "shape": (len(schema["state_names"]),), "names": schema["state_names"]
    }
    feats["action"] = {"dtype": "float32", "shape": (len(schema["action_names"]),), "names": schema["action_names"]}
    return feats


def shard_worker(shard_idx: int, files: list, shard_root: str, schema: dict, cfg: dict, progress, results) -> None:
    # Runs in a non-daemonic process: save_episode() encodes the cameras in its own process pool,
    # which daemonic multiprocessing.Pool workers are not allowed to start.
    try:
        results.put((shard_idx, write_shard(shard_idx, files, shard_root, schema, cfg, progress), None))
    except BaseException as e:
        import traceback

        results.put((shard_idx, None, traceback.format_exc()))
        raise SystemExit(1) from e


def write_shard(shard_idx: int, files: list, shard_root: str, schema: dict, cfg: dict, progress) -> list:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=f"{cfg['repo_id']}_shard{shard_idx}",
        root=shard_root,
        fps=schema["fps"],
        features=features(schema),
        robot_type=cfg["robot_type"],
        use_videos=True,
        image_writer_threads=4,
    )
    cameras = list(schema["cameras"])
    sources = []
    for f in files:
        with np.load(f) as z:
            images = load_images(z)  # z[key] decompresses on every access; load each array once
            if (s := episode_schema(z, images)) != schema:
                raise ValueError(f"{f} does not match the first episode: {s} vs {schema}")
            variant = str(z["variant"])
            task = instruction_for(variant)
            state, action = z["state"], z["action"]
            for t in range(len(state)):
                frame = {f"observation.images.{c}": images[c][t] for c in cameras}
                frame["observation.state"] = state[t]
                frame["action"] = action[t]
                frame["task"] = task
                dataset.add_frame(frame)
            dataset.save_episode()
            sources.append(
                {
                    "variant": variant,
                    "uuid": str(z["uuid"]),
                    "seed": int(z["seed"]),
                    "source": str(z["source"]),
                    "task": task,
                    "length": int(len(state)),
                }
            )
        progress.put(1)
    dataset.finalize()
    return sources


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to the conversion config YAML")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    render_dir, output_dir, shards_dir = (Path(cfg[k]) for k in ("render_dir", "output_dir", "shards_dir"))

    files = sorted(str(f) for f in render_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise SystemExit(f"No rendered episodes in {render_dir}")
    if output_dir.exists():
        raise SystemExit(f"{output_dir} already exists; remove it first")
    if render_dir in output_dir.parents or render_dir in shards_dir.parents:
        raise SystemExit("output_dir and shards_dir must be outside render_dir, which is deleted at the end")
    if shards_dir.exists():
        shutil.rmtree(shards_dir)
    shards_dir.mkdir(parents=True)
    with np.load(files[0]) as z:
        schema = episode_schema(z, load_images(z))

    # Contiguous blocks keep the aggregated episode order equal to the sorted file order.
    n = min(cfg["shards"], len(files))
    bounds = np.linspace(0, len(files), n + 1).astype(int)
    blocks = [files[bounds[i] : bounds[i + 1]] for i in range(n)]
    shard_roots = [shards_dir / f"shard_{i}" for i in range(n)]
    print(
        f"{len(files)} episodes (action_mode={schema['action_mode']}, fps={schema['fps']}, "
        f"cameras={list(schema['cameras'])}) -> {n} shards -> {output_dir}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    progress, results = ctx.Queue(), ctx.Queue()
    workers = [
        ctx.Process(target=shard_worker, args=(i, blocks[i], str(shard_roots[i]), schema, cfg, progress, results))
        for i in range(n)
    ]
    for w in workers:
        w.start()

    shard_sources = {}
    with tqdm(total=len(files), desc="Writing episodes", unit="ep", dynamic_ncols=True) as bar:
        while len(shard_sources) < n:
            while not progress.empty():
                progress.get()
                bar.update()
            while not results.empty():
                idx, sources, error = results.get()
                if error:
                    for w in workers:
                        w.terminate()
                    raise SystemExit(f"Shard {idx} failed:\n{error}")
                shard_sources[idx] = sources
            dead = [i for i, w in enumerate(workers) if w.exitcode not in (None, 0) and i not in shard_sources]
            if dead and results.empty():
                raise SystemExit(f"Shard(s) {dead} exited without reporting a result")
            time.sleep(0.5)
        while not progress.empty():
            progress.get()
            bar.update()
    for w in workers:
        w.join()
    sources = [row for i in range(n) for row in shard_sources[i]]

    from lerobot.datasets.aggregate import aggregate_datasets

    print("Aggregating shards ...", flush=True)
    aggregate_datasets(
        repo_ids=[f"{cfg['repo_id']}_shard{i}" for i in range(n)],
        aggr_repo_id=cfg["repo_id"],
        roots=shard_roots,
        aggr_root=output_dir,
    )

    meta = output_dir / "meta"
    with (meta / "roboeval_source.jsonl").open("w") as f:
        for episode_index, row in enumerate(sources):
            f.write(json.dumps({"episode_index": episode_index, **row}) + "\n")
    for name, kept in (("config.yaml", "roboeval_render.yaml"), ("render_log.jsonl", "roboeval_render_log.jsonl")):
        if (render_dir / name).exists():
            shutil.copy(render_dir / name, meta / kept)
    (meta / "roboeval_convert.yaml").write_text(args.config.read_text())

    # The rendered episodes and the shards are only intermediate: delete them once the final dataset holds
    # every episode and frame.
    info = json.loads((meta / "info.json").read_text())
    n_frames = sum(r["length"] for r in sources)
    if (info["total_episodes"], info["total_frames"]) != (len(files), n_frames):
        raise SystemExit(
            f"{output_dir} has {info['total_episodes']} episodes / {info['total_frames']} frames, expected "
            f"{len(files)} / {n_frames}; keeping {render_dir} and {shards_dir}"
        )
    shutil.rmtree(shards_dir)
    shutil.rmtree(render_dir)
    print(f"Done: {len(sources)} episodes, {n_frames} frames at {output_dir}; deleted {render_dir} and {shards_dir}",
          flush=True)


if __name__ == "__main__":
    main()
