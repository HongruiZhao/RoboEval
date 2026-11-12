"""
Replay RoboEval demos, keep the successful ones, and record when each demo's motion starts.

Writes to `output_dir` (from the config):
    success_demo.jsonl     successful demos only (success = the task's success check holds at the last step)
    evaluated_demos.jsonl  every evaluated demo; used to resume an interrupted run
    config.yaml            a copy of the config used

Some demos idle near the start pose before the operator starts moving. 
`motion_start_step` is the first step where 
    * any arm joint target has moved more than `idle_threshold` rad from the demo's first action
    * or a gripper command has flipped 

Usage (from the RoboEval repo root, `roboeval` env):
    python data_generation/eval_demos.py --config data_generation/configs/eval_demos.yaml
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import yaml
from roboeval.demonstrations.demo import Demo
from roboeval.roboeval_env import CONTROL_FREQUENCY_MAX

_envs = {}


def _env_for(demo):
    key = demo.metadata.environment_data.env_name
    if key not in _envs:
        for old in _envs.values():  # keep one env per worker to bound memory
            old.close()
        _envs.clear()
        _envs[key] = demo.metadata.get_env(CONTROL_FREQUENCY_MAX, render_mode=None)
    return _envs[key]


def motion_start(actions: np.ndarray, n_grippers: int, threshold: float, gripper_change: float) -> int:
    """Index of the first action that departs from the first action (arm > threshold rad, or a gripper flip)."""
    arm = np.abs(actions[:, :-n_grippers] - actions[0, :-n_grippers]).max(axis=1) > threshold
    grip = np.abs(actions[:, -n_grippers:] - actions[0, -n_grippers:]).max(axis=1) > gripper_change
    moved = arm | grip
    return int(np.argmax(moved)) if moved.any() else len(actions)


def evaluate(job):
    path, variant, cfg = job
    warnings.filterwarnings("ignore")

    t0 = time.time()
    rec = {"file": path, "variant": variant}
    try:
        demo = Demo.from_safetensors(path)
        env = _env_for(demo)
        actions = np.array([s.executed_action for s in demo.timesteps])
        start = motion_start(actions, len(env.robot.grippers), cfg["idle_threshold"], cfg["gripper_change"])
        env.reset(seed=demo.seed)
        # Check success after every step, as a normal (non-fast) env.step does: some success checks are
        # stateful (CubeHandover records which gripper grasped first) and need to see every step.
        ever = False
        for action in actions:
            env.step(action, fast=True)
            ever = bool(env.success) or ever
        final = bool(env.success)
        rec.update(steps=len(actions), final_success=final, ever_success=ever or final,
                   final_fail=bool(env.fail), healthy=bool(env.is_healthy),
                   motion_start_step=start, motion_start_s=round(start / CONTROL_FREQUENCY_MAX, 3))
    except Exception as e:  # keep going; report per-file errors
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="Path to the demo evaluation config YAML")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    replay_cfg = {k: cfg[k] for k in ("idle_threshold", "gripper_change")}

    root = Path(cfg["demo_root"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(args.config.read_text())  # copy of the config used
    success_path, evaluated_path = out_dir / "success_demo.jsonl", out_dir / "evaluated_demos.jsonl"

    available = sorted(d.name for d in root.iterdir() if d.is_dir())
    variants = cfg.get("tasks") or available
    if unknown := sorted(set(variants) - set(available)):
        raise SystemExit(f"Unknown task variants (no folder under {root}): {unknown}")
    files = sorted(f for v in variants for f in (root / v).glob("*/lightweight/*.safetensors"))

    done = set()
    if evaluated_path.exists():
        done = {json.loads(l)["file"] for l in evaluated_path.read_text().splitlines() if l.strip()}
    todo = [f for f in files if str(f) not in done]
    n_done = len(files) - len(todo)

    print(f"{len(variants)} variants, {len(files)} demos, {n_done} already evaluated, "
          f"{len(todo)} to evaluate -> {out_dir}", flush=True)

    jobs = [(str(f), f.relative_to(root).parts[0], replay_cfg) for f in todo]
    successes = 0
    with Pool(cfg["workers"], maxtasksperchild=200) as pool, evaluated_path.open("a") as evaluated_f, \
            success_path.open("a") as success_f:
        for n, rec in enumerate(pool.imap_unordered(evaluate, jobs, chunksize=1), 1):
            evaluated_f.write(json.dumps(rec) + "\n")
            evaluated_f.flush()
            if rec.get("final_success"):
                success_f.write(json.dumps(rec) + "\n")
                success_f.flush()
                successes += 1
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} evaluated, {successes} successful", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    main()
