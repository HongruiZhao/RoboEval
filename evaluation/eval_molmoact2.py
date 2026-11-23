"""Evaluate a LeRobot-trained MolmoAct2 checkpoint on RoboEval tasks.

Runs in the `roboeval` conda env (simulation, success checks, metrics, videos). LeRobot inference runs
in a separate process in the `molmoact2` env (`molmoact2_policy_server.py`), which this script starts
and talks to over a local socket, because the two envs' numpy / mujoco / gymnasium pins conflict.

Observations and actions follow the training dataset (`dataset_root`). Its meta/roboeval_render.yaml, written
by data_generation/render_demos.py and copied by convert_to_lerobot.py, gives the action mode, fps (= control
frequency) and cameras. The env uses the matching RoboEval action mode (as in examples/2_convert_and_replay.py),
so the policy's actions are passed to env.step unchanged:
    joint_absolute / joint_delta   state: 14 arm joint angles + 2 gripper openings
                                   action: 14 arm joint targets / their change + 2 gripper commands
    ee_absolute / ee_delta         state: per arm [x, y, z, rotation vector] (FK) + 2 gripper openings
                                   action: per arm [x, y, z, rotation vector] / its change + 2 gripper commands

Usage (from the RoboEval repo root, `roboeval` env):
    MUJOCO_GL=egl python evaluation/eval_molmoact2.py --config evaluation/configs/molmoact2_roboeval.yaml
"""

import argparse
import json
import os
import subprocess
import time
import warnings
from collections import defaultdict
from multiprocessing.connection import Client
from pathlib import Path

import imageio
import numpy as np
import yaml

import roboeval.envs
from roboeval.action_modes import JointPositionActionMode
from roboeval.robots.configs.panda import BimanualPanda
from roboeval.utils.observation_config import CameraConfig, ObservationConfig
from roboeval.utils.shared import find_class_in_module

AUTHKEY = b"molmoact2-roboeval"
SERVER_SCRIPT = Path(__file__).resolve().parent / "molmoact2_policy_server.py"
"""
    (Hongrui's comment)
    MuJoCo always runs at a fixed 500 Hz (timestep 0.002 s). 
    The control frequency decides how many of those physics steps one env.step(action) covers.
    It is the fps the training data was rendered at.
"""
ACTION_MODES = ("joint_absolute", "joint_delta", "ee_absolute", "ee_delta")
# robot.qpos = [left arm 7, left fingers 2, right arm 7, right fingers 2]
ARM_QPOS = np.r_[0:7, 9:16]


def encode(arr: np.ndarray) -> dict:
    arr = np.ascontiguousarray(arr)
    return {"data": arr.tobytes(), "dtype": arr.dtype.str, "shape": arr.shape}


def decode(packed: dict) -> np.ndarray:
    return np.frombuffer(packed["data"], dtype=packed["dtype"]).reshape(packed["shape"])


def start_policy_server(cfg: dict) -> tuple[subprocess.Popen, object]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg["gpu"]))
    log = open(Path(cfg["output_dir"]) / "policy_server.log", "a")
    server = subprocess.Popen(
        [cfg["policy_python"], str(SERVER_SCRIPT), cfg["checkpoint"], cfg["dataset_root"], str(cfg["port"])],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    print("Starting policy server (model loading takes a few minutes) ...", flush=True)
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"Policy server exited; see {log.name}")
        try:
            return server, Client(("localhost", cfg["port"]), authkey=AUTHKEY)
        except ConnectionRefusedError:
            time.sleep(5)


def dataset_io(dataset_root: Path) -> dict:
    """Action mode, fps and cameras ({name: {resolution, pos, quat}}) the training data was rendered with."""
    render_cfg = dataset_root / "meta" / "roboeval_render.yaml"
    render = yaml.safe_load(render_cfg.read_text())
    if render["action_mode"] not in ACTION_MODES:
        raise ValueError(f"Unknown action_mode {render['action_mode']!r} in {render_cfg}")
    return {k: render[k] for k in ("action_mode", "fps", "cameras")}


def make_env(variant: str, io: dict):
    env_cls = find_class_in_module(roboeval.envs, variant)
    if env_cls is None:
        raise ValueError(f"Unknown RoboEval task variant {variant!r}")
    mode = io["action_mode"]
    return env_cls(
        action_mode=JointPositionActionMode(absolute=not mode.endswith("delta"), ee=not mode.startswith("joint"),
                                            floating_base=True, floating_dofs=[]),
        observation_config=ObservationConfig(
            cameras=[CameraConfig(name=c, rgb=True, depth=False, resolution=tuple(cam["resolution"]),
                                  pos=cam.get("pos"), quat=cam.get("quat")) for c, cam in io["cameras"].items()]
        ),
        render_mode=None,
        robot_cls=BimanualPanda,
        control_frequency=io["fps"],
    )


def policy_state(env, mode: str) -> np.ndarray:
    """Current state, in the same convention as the training data."""
    robot = env.robot
    arm = robot.qpos[ARM_QPOS]
    if not mode.startswith("joint"):
        arm = robot.forward_kinematics(arm)
    return np.concatenate([arm, robot.qpos_grippers]).astype(np.float32)


def family_of(variant: str) -> str:
    """Task family of a variant, e.g. LiftPotPositionAndOrientation -> LiftPot, RotateValveObstacle -> RotateValve."""
    return variant.split("Position")[0].split("Orientation")[0].split("Obstacle")[0]


def to_json(value):
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_episode(env, conn, io: dict, task: str, seed: int, max_steps: int, record: bool) -> tuple[dict, list]:
    mode, cameras = io["action_mode"], list(io["cameras"])
    obs, info = env.reset(seed=seed)
    conn.send({"cmd": "reset"})
    conn.recv()
    frames, success, steps = [], False, 0
    for steps in range(1, max_steps + 1):
        images = {c: obs[f"rgb_{c}"] for c in cameras}  # uint8 CHW
        if record:
            frames.append(np.concatenate([np.moveaxis(images[c], 0, -1) for c in cameras], axis=1))
        conn.send({"cmd": "act", "images": {c: encode(i) for c, i in images.items()},
                   "state": encode(policy_state(env, mode)), "task": task})
        action = decode(conn.recv()["action"]).astype(np.float64)
        if not np.isfinite(action).all():
            raise RuntimeError(f"Non-finite action from policy: {action}")
        if action.shape != env.action_space.shape:
            raise RuntimeError(f"Policy action shape {action.shape} != env action space {env.action_space.shape}")
        action = np.clip(action, env.action_space.low, env.action_space.high)  # e.g. gripper slightly < 0
        obs, reward, terminated, truncated, info = env.step(action)
        if env.success:
            success = True
            break
        if terminated or truncated:
            break
    return {"success": success, "steps": steps, "metrics": to_json(info)}, frames


def summarize(episodes: list[dict], out_dir: Path) -> None:
    by_variant = defaultdict(list)
    for e in episodes:
        by_variant[e["variant"]].append(e["success"])
    by_family = defaultdict(list)
    for v, s in by_variant.items():
        by_family[family_of(v)].extend(s)
    rate = lambda s: sum(s) / len(s)
    summary = {
        "overall": {"success_rate": rate([e["success"] for e in episodes]), "episodes": len(episodes)},
        "per_family": {f: {"success_rate": rate(s), "episodes": len(s)} for f, s in sorted(by_family.items())},
        "per_variant": {v: {"success_rate": rate(s), "episodes": len(s)} for v, s in sorted(by_variant.items())},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["| Task variant | Success | Episodes |", "|---|---|---|"]
    lines += [f"| {v} | {r['success_rate']:.0%} | {r['episodes']} |" for v, r in summary["per_variant"].items()]
    lines += ["", "| Task family | Success | Episodes |", "|---|---|---|"]
    lines += [f"| {f} | {r['success_rate']:.0%} | {r['episodes']} |" for f, r in summary["per_family"].items()]
    lines += ["", f"**Overall: {summary['overall']['success_rate']:.1%} over {len(episodes)} episodes**"]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True, help="Path to the evaluation config YAML")
    config_path = parser.parse_args().config
    cfg = yaml.safe_load(config_path.read_text())
    out_dir = Path(cfg["output_dir"])
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(config_path.read_text())  # verbatim copy of the config used

    # Training instruction per variant, from the training dataset's sidecar.
    sources = [json.loads(l) for l in (Path(cfg["dataset_root"]) / "meta/roboeval_source.jsonl").read_text().splitlines()]
    task_of = {s["variant"]: s["task"] for s in sources}
    variants = cfg.get("tasks") or sorted(task_of) # if cfg tasks is empty, use sorted(task_of)
    max_steps = int(np.ceil(cfg["max_steps_factor"] * max(s["length"] for s in sources)))
    io = dataset_io(Path(cfg["dataset_root"]))
    print(f"action_mode={io['action_mode']}, fps={io['fps']}, cameras={list(io['cameras'])}", flush=True)

    episodes_path = out_dir / "episodes.jsonl"
    done = [json.loads(l) for l in episodes_path.read_text().splitlines()] if episodes_path.exists() else []
    finished = {(e["variant"], e["episode"]) for e in done} # for when run gets interrupted and needs to be resumed

    server, conn = start_policy_server(cfg)
    try:
        for variant in variants:
            todo = [i for i in range(cfg["episodes_per_task"]) if (variant, i) not in finished]
            if not todo:
                continue
            env = make_env(variant, io)
            """
                (Hongrui's comment)
                the smallest demo seed is 2,621,411
                So no eval episode replays a training layout
            """
            for i in todo:
       
                seed = cfg["seed"] + i 
                record = i < cfg["videos_per_task"]
                t0 = time.time()
                result, frames = run_episode(env, conn, io, task_of[variant], seed, max_steps, record)
                result = {"variant": variant, "episode": i, "seed": seed, "max_steps": max_steps,
                          "seconds": round(time.time() - t0, 1), **result}
                with episodes_path.open("a") as f:
                    f.write(json.dumps(result) + "\n")
                done.append(result)
                if record:
                    video_dir = out_dir / "videos" / variant
                    video_dir.mkdir(parents=True, exist_ok=True)
                    imageio.mimsave(video_dir / f"ep{i:02d}.mp4", frames, fps=io["fps"])
                print(f"[{variant} ep {i}] success={result['success']} steps={result['steps']}/{max_steps} "
                      f"({result['seconds']} s)", flush=True)
            env.close()
            summarize(done, out_dir)
    finally:
        conn.send({"cmd": "close"})
        server.wait(timeout=60)
    summarize(done, out_dir)
    print((out_dir / "summary.md").read_text())
"""

"""

if __name__ == "__main__":
    main()
