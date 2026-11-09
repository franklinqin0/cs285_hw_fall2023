"""Record fresh evaluation episodes from an existing SAC/REDQ checkpoint."""

import argparse
import json
import os
from pathlib import Path

# Set before importing MuJoCo; CPU rendering avoids the historical EGL stall.
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "1")

import numpy as np
import torch

import cs285.env_configs
from cs285.agents.soft_actor_critic import SoftActorCritic
from cs285.infrastructure import pytorch_util as ptu, utils
from cs285.infrastructure.logger import Logger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--num_episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.num_episodes < 1:
        parser.error("--num_episodes must be positive")

    run_dir = args.run_dir.resolve()
    config_kwargs = json.loads((run_dir / "run_config.json").read_text())["config"]
    kwargs = config_kwargs.copy()
    config = cs285.env_configs.configs[kwargs.pop("base_config")](**kwargs)
    checkpoint_path = run_dir / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    ptu.init_gpu(use_gpu=False)
    env = config["make_env"](render=True)
    logger = None
    try:
        agent = SoftActorCritic(
            env.observation_space.shape, env.action_space.shape[0],
            **config["agent_kwargs"],
        )
        agent.load_state_dict(checkpoint["agent_state_dict"], strict=True)
        agent.eval()
        args.output_dir.mkdir(parents=True, exist_ok=False)
        logger = Logger(str(args.output_dir))
        ep_len = config["ep_len"] or env.spec.max_episode_steps
        fps = env.metadata["render_fps"]
        episodes = []
        for episode in range(args.num_episodes):
            seed = args.seed + episode
            np.random.seed(seed)
            torch.manual_seed(seed)
            env.reset(seed=seed)
            env.action_space.seed(seed)
            with torch.inference_mode():
                path = utils.sample_trajectory(env, agent, ep_len, render=True)
            frames = path["image_obs"]
            if frames.ndim != 4 or frames.shape[-1] != 3:
                raise RuntimeError(f"Invalid video shape: {frames.shape}")
            if not np.all(frames.max(axis=(1, 2, 3)) > 0):
                raise RuntimeError("Black frame detected; refusing to save this rollout")
            if len(frames) > 1 and not np.any(frames[1:] != frames[:-1]):
                raise RuntimeError("Video contains only identical frames")
            title = f"rerecorded_episode_{episode + 1}"
            logger.log_paths_as_videos(
                [path], int(checkpoint["step"]), max_videos_to_save=1,
                fps=fps, video_title=title,
            )
            result = {
                "episode": episode + 1, "seed": seed,
                "return": float(path["reward"].sum()),
                "length": len(path["reward"]), "frames": len(frames),
            }
            episodes.append(result)
            logger.log_scalar(result["return"], "rerecorded_return", episode + 1)
            logger.flush()
            print(json.dumps(result), flush=True)
        metadata = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": int(checkpoint["step"]),
            "config": config_kwargs, "episodes": episodes, "fps": fps,
            "policy": "stochastic (same action sampling as training evaluation)",
            "render_backend": os.environ["MUJOCO_GL"],
            "torch_version": str(torch.__version__),
            "note": "New evaluations of final weights; not historical training rollouts.",
        }
        (args.output_dir / "recording.json").write_text(json.dumps(metadata, indent=2) + "\n")
    finally:
        env.close()
        if logger is not None:
            logger._summ_writer.close()


if __name__ == "__main__":
    main()
