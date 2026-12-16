"""Оценка обученной политики (уроки 5–8): success rate, награда, видео.

Метрики совпадают с inference.py:
  захват - куб поднялся выше GRASP_Z_THRESHOLD (оторван от стола);
  успех  - куб ближе SUCCESS_THRESHOLD к целевой точке в конце эпизода.

Примеры:
    python3 scripts/eval_policy.py --checkpoint logs/my_first_run/model_1000.pt
    python3 scripts/eval_policy.py --checkpoint ... --cube_x 0.2 --cube_y 0.12
    python3 scripts/eval_policy.py --checkpoint ... --obs_noise 0.1
    python3 scripts/eval_policy.py --checkpoint ... --record artifacts/exp1.mp4 --episodes 5
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import jax
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg
from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

jax.config.update("jax_default_matmul_precision", "highest")

GRASP_Z_THRESHOLD = 0.2
SUCCESS_THRESHOLD = 0.05


def parse_args():
    p = argparse.ArgumentParser(description="Оценка политики PandaPickCube")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--cube_x", type=float, default=None)
    p.add_argument("--cube_y", type=float, default=None)
    p.add_argument("--obs_noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--record", type=str, default=None)
    p.add_argument("--render_every", type=int, default=2)
    p.add_argument("--json", type=str, default=None)
    return p.parse_args()


def build_policy(checkpoint_path, device):
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)
    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = registry.load(ENV_NAME, config=env_cfg)
    brax_env = wrapper_torch.RSLRLBraxWrapper(
        env, num_actors=1, seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=1, device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    brax_env.cfg = {}
    cfg_dict = build_runner_cfg(env.observation_size)
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    runner = OnPolicyRunner(brax_env, cfg_dict, ckpt_dir, device=device)
    runner.load(checkpoint_path, map_location=device)
    return env, env_cfg, runner.get_inference_policy(device=device)


def set_cube_pos(state, cube_x, cube_y):
    """Куб - freejoint после 9 DOF руки: qpos[9:12] = x, y, z."""
    qpos = state.data.qpos
    if cube_x is not None:
        qpos = qpos.at[..., 9].set(cube_x)
    if cube_y is not None:
        qpos = qpos.at[..., 10].set(cube_y)
    return state.replace(data=state.data.replace(qpos=qpos))


def cube_z(state):
    return float(state.data.qpos[..., 11])


def pos_err(state):
    q = state.data.qpos
    cube = np.array([float(q[..., 9]), float(q[..., 10]), float(q[..., 11])])
    target = np.array(state.info["target_pos"]).flatten()
    return float(np.linalg.norm(target - cube))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)
    print(f"Чекпоинт: {args.checkpoint}")
    env, env_cfg, policy = build_policy(args.checkpoint, device)
    is_dict_obs = isinstance(env.observation_size, dict)
    jit_reset, jit_step = jax.jit(env.reset), jax.jit(env.step)
    print(f"Эпизодов: {args.episodes} | cube_x={args.cube_x} "
          f"cube_y={args.cube_y} obs_noise={args.obs_noise}\n")

    frames, episodes = [], []
    t0 = time.time()
    for ep in range(args.episodes):
        state = jit_reset(jax.random.PRNGKey(args.seed + ep))
        if args.cube_x is not None or args.cube_y is not None:
            state = set_cube_pos(state, args.cube_x, args.cube_y)
        traj = [state]
        total_reward, max_cube_z, err = 0.0, cube_z(state), pos_err(state)
        for _ in range(env_cfg.episode_length):
            obs = state.obs["state"] if is_dict_obs else state.obs
            obs_t = wrapper_torch._jax_to_torch(obs)
            if args.obs_noise > 0.0:
                obs_t = obs_t + torch.randn_like(obs_t) * args.obs_noise
            with torch.no_grad():
                action = policy({"state": obs_t})
                action = torch.clip(action, -1.0, 1.0)
            state = jit_step(state, wrapper_torch._torch_to_jax(action.flatten()))
            traj.append(state)
            total_reward += float(state.reward)
            max_cube_z = max(max_cube_z, cube_z(state))
            err = pos_err(state)
            if bool(state.done):
                break
        grasped = max_cube_z > GRASP_Z_THRESHOLD
        success = err < SUCCESS_THRESHOLD
        episodes.append({"episode": ep + 1, "reward": round(total_reward, 3),
                         "grasped": grasped, "success": success,
                         "final_pos_err": round(err, 4)})
        print(f"  Эпизод {ep + 1}/{args.episodes}: reward={total_reward:7.2f} "
              f"захват={'ДА' if grasped else 'нет'} "
              f"успех={'ДА' if success else 'нет'} (до цели {err:.3f} м)")
        if args.record:
            frames.extend(list(env.render(traj[::args.render_every],
                                          height=480, width=640)))

    n = len(episodes)
    successes = sum(int(e["success"]) for e in episodes)
    grasps = sum(int(e["grasped"]) for e in episodes)
    mean_reward = sum(e["reward"] for e in episodes) / n
    summary = {"checkpoint": os.path.abspath(args.checkpoint), "episodes": n,
               "successes": successes, "grasps": grasps,
               "success_rate": round(successes / n, 3),
               "grasp_rate": round(grasps / n, 3),
               "mean_reward": round(mean_reward, 2),
               "cube_x": args.cube_x, "cube_y": args.cube_y,
               "obs_noise": args.obs_noise,
               "wall_seconds": round(time.time() - t0, 1),
               "per_episode": episodes}
    print(f"\nИтого: захватов {grasps}/{n}, success rate = {successes}/{n} "
          f"({100 * successes / n:.0f}%), средняя награда {mean_reward:.2f}")

    if args.record and frames:
        import imageio.v3 as iio
        os.makedirs(os.path.dirname(os.path.abspath(args.record)) or ".", exist_ok=True)
        fps = 1.0 / env.dt / args.render_every
        iio.imwrite(args.record, np.stack(frames), fps=fps)
        print(f"Видео: {args.record} ({len(frames)} кадров, {fps:.0f} fps)")

    print("RESULT_JSON " + json.dumps(summary, ensure_ascii=False))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
