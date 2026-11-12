"""
Render the successful RoboEval demos into per-episode camera frames, states and actions.

Replays every demo listed in `success_demos` (the success_demo.jsonl from data_generation/eval_demos.py) at its
recorded 500 Hz and records one frame every 500 / `fps` steps. 

Saved to `output_dir`:
    <variant>__<uuid>.npz   one per episode, T = number of frames:
        image_<camera>        (T, H, W, 3) uint8 RGB, one per configured camera
        state                 (T, D) float32
                                joint_* modes: 14 arm joint angles (rad) + 2 gripper openings, D = 16
                                ee_* modes:    per arm [x, y, z, rvx, rvy, rvz] + 2 gripper openings, D = 14
        action                (T, D) float32, in the configured action_mode:
                                joint_absolute / joint_delta: 14 arm joint targets / their change since the
                                                              previous frame + 2 gripper commands
                                ee_absolute / ee_delta:       per arm [x, y, z, rvx, rvy, rvz] / its change
                                                              + 2 gripper commands
        state_names, action_names, action_mode, fps
        first_frame           frames dropped from the start as idle (skip_idle)
        variant, uuid, seed, source
      EE poses: position + rotation vector from robot.forward_kinematics. Gripper opening (state): 1 = open,
      0 = closed. Gripper command (action, absolute in every mode): 0 = open, 1 = closed.
    render_log.jsonl         one line per demo: frames written, or "skipped" / "error"; used to resume
    config.yaml              copy of the config used

Usage (from the RoboEval repo root, `roboeval` env):
    python data_generation/render_demos.py                       # data_generation/configs/render_demos.yaml
    python data_generation/render_demos.py --config path/to/render_demos.yaml
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco is imported

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
import yaml
from roboeval.demonstrations.demo import Demo
from roboeval.demonstrations.demo_converter import DemoConverter
from roboeval.roboeval_env import CONTROL_FREQUENCY_MAX
from roboeval.utils.observation_config import CameraConfig, ObservationConfig

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "render_demos.yaml"
ACTION_MODES = ("joint_absolute", "joint_delta", "ee_absolute", "ee_delta")

# robot.qpos = [left arm 7, left fingers 2, right arm 7, right fingers 2]
ARM_QPOS = np.r_[0:7, 9:16]
JOINT_NAMES = [f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
EE_NAMES = [f"{side}_{k}" for side in ("left", "right") for k in ("x", "y", "z", "rvx", "rvy", "rvz")]
GRIPPER_NAMES = ["left_gripper", "right_gripper"]

_env = {}


def _get_env(demo, cameras: dict):
    key = demo.metadata.environment_data.env_name
    if key not in _env:
        for old in _env.values():  # one env per worker to bound memory
            old.close()
        _env.clear()
        md = demo.metadata
        _env[key] = md.env_cls(
            action_mode=md.get_action_mode(),
            observation_config=ObservationConfig(
                cameras=[
                    CameraConfig(name=name, rgb=True, depth=False, resolution=tuple(cam["resolution"]),
                                 pos=cam.get("pos"), quat=cam.get("quat"))
                    for name, cam in cameras.items()
                ]
            ),
            render_mode=None,
            control_frequency=CONTROL_FREQUENCY_MAX,
            robot_cls=md.robot_cls,
        )
    return _env[key]


def convert_actions(demo: Demo, robot, fps: int, action_mode: str) -> np.ndarray:
    """Per-frame actions, computed as examples/8_replay_to_lerobot.py does (decimate, then convert)."""
    decimated = DemoConverter.decimate(demo, fps, CONTROL_FREQUENCY_MAX, robot=robot)
    if action_mode == "joint_absolute":
        converted = decimated
    elif action_mode == "joint_delta":
        converted = DemoConverter.absolute_to_delta(decimated)
    elif action_mode == "ee_absolute":
        converted = DemoConverter.joint_to_ee(decimated)
    else:
        converted = DemoConverter.joint_absolute_to_ee_delta(decimated)
    # absolute_to_delta may append one step carrying clipped-off remainder; like 8_replay_to_lerobot.py,
    # only the actions paired with an observation frame are kept.
    return np.array([ts.executed_action for ts in converted.timesteps[: len(decimated.timesteps)]], np.float32)


def render(job):
    path, variant, motion_start_step, out_dir, cfg = job
    warnings.filterwarnings("ignore")
    path = Path(path)
    uuid = path.stem
    out = Path(out_dir) / f"{variant}__{uuid}.npz"
    rec = {"file": str(path), "variant": variant, "uuid": uuid}
    t0 = time.time()
    try:
        demo = Demo.from_safetensors(path)
        env = _get_env(demo, cfg["cameras"])
        cameras = list(cfg["cameras"])
        k = CONTROL_FREQUENCY_MAX // cfg["fps"]
        actions_500hz = np.array([s.executed_action for s in demo.timesteps], np.float32)

        # Replay the original 500 Hz actions; render and record the joint state at the start of every window.
        env.reset(seed=demo.seed)
        frames = {c: [] for c in cameras}
        arm_qpos, grippers = [], []
        for start in range(0, len(actions_500hz), k):
            obs = env.get_observation()
            for c in cameras:
                frames[c].append(np.moveaxis(obs[f"rgb_{c}"], 0, -1))  # CHW -> HWC
            arm_qpos.append(env.robot.qpos[ARM_QPOS].copy())
            grippers.append(np.array(env.robot.qpos_grippers, np.float32))
            for a in actions_500hz[start : start + k]:
                env.step(a, fast=True)
                env.success  # every step: some success checks are stateful (CubeHandover's first gripper)

        if not env.success:
            rec["skipped"] = "replay did not end in success"
        else:
            # Actions and EE states use a separate robot instance (as DemoConverter does), so FK never touches
            # the replayed simulation.
            robot = demo.metadata.get_robot()
            mode = cfg["action_mode"]
            actions = convert_actions(demo, robot, cfg["fps"], mode)
            n = len(arm_qpos)
            if len(actions) != n:
                raise RuntimeError(f"{len(actions)} converted actions for {n} frames")
            arm_qpos, grippers = np.array(arm_qpos), np.array(grippers)
            if mode.startswith("ee"):
                arm_state = np.array([robot.forward_kinematics(q) for q in arm_qpos], np.float32)
                names = EE_NAMES + GRIPPER_NAMES
            else:
                arm_state = arm_qpos.astype(np.float32)
                names = JOINT_NAMES + GRIPPER_NAMES
            state = np.concatenate([arm_state, grippers], axis=1)

            first = motion_start_step // k if cfg["skip_idle"] else 0
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                **{f"image_{c}": np.stack(frames[c][first:]) for c in cameras},
                state=state[first:],
                action=actions[first:],
                state_names=np.array(names),
                action_names=np.array(names),
                action_mode=mode,
                fps=cfg["fps"],
                first_frame=first,
                variant=variant,
                uuid=uuid,
                seed=int(demo.seed),
                source=str(path),
            )
            os.replace(tmp, out)
            rec.update(frames=n - first, idle_frames_dropped=first)
    except Exception as e:  # keep going; report per-file errors
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to the render config YAML")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["action_mode"] not in ACTION_MODES:
        raise SystemExit(f"action_mode must be one of {ACTION_MODES}, got {cfg['action_mode']!r}")
    if CONTROL_FREQUENCY_MAX % cfg["fps"]:
        raise SystemExit(f"fps must divide {CONTROL_FREQUENCY_MAX}, got {cfg['fps']}")

    from tqdm import tqdm

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(args.config.read_text())  # copy of the config used

    rows = [json.loads(l) for l in Path(cfg["success_demos"]).read_text().splitlines() if l.strip()]
    rows = sorted((r for r in rows if r.get("final_success")), key=lambda r: (r["variant"], Path(r["file"]).name))
    if cfg.get("demos_per_variant"):
        by_variant = {}
        for r in rows:
            by_variant.setdefault(r["variant"], []).append(r)
        rows = [r for rs in by_variant.values() for r in rs[: cfg["demos_per_variant"]]]

    log = out_dir / "render_log.jsonl"
    # Episodes whose replay already failed stay excluded: some replays are not reproducible, and a
    # retry that happens to succeed would make the dataset depend on how often the script was run.
    skipped = set()
    if log.exists():
        skipped = {json.loads(l)["file"] for l in log.read_text().splitlines() if l.strip() and "skipped" in l}
    rows = [r for r in rows if r["file"] not in skipped]
    todo = [r for r in rows if not (out_dir / f"{r['variant']}__{Path(r['file']).stem}.npz").exists()]
    print(
        f"{len(rows)} episodes selected ({len(skipped)} excluded after a failed replay), "
        f"{len(rows) - len(todo)} already rendered, {len(todo)} to render "
        f"(action_mode={cfg['action_mode']}, fps={cfg['fps']}) -> {out_dir}",
        flush=True,
    )

    render_cfg = {k: cfg[k] for k in ("fps", "action_mode", "skip_idle", "cameras")}
    jobs = [(r["file"], r["variant"], r.get("motion_start_step", 0), str(out_dir), render_cfg) for r in todo]
    # Spawn (not fork): this process has already imported MuJoCo/EGL, and forked children cannot create their
    # own EGL rendering context (EGL_BAD_ALLOC). Spawned workers initialise EGL themselves.
    with mp.get_context("spawn").Pool(cfg["workers"], maxtasksperchild=100) as pool, log.open("a") as log_f:
        bar = tqdm(total=len(rows), initial=len(rows) - len(todo), desc="Rendering", unit="ep", dynamic_ncols=True)
        problems = 0
        for rec in pool.imap_unordered(render, jobs):
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            problems += "error" in rec or "skipped" in rec
            bar.set_postfix(problems=problems)
            bar.update()
        bar.close()
    print(f"done; {problems} episodes skipped or errored (see {log})", flush=True)


if __name__ == "__main__":
    main()
