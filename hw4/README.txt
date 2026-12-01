1) See hw1 if you'd like to see installation instructions. You do NOT have to redo them.
2) See the PDF for the rest of the instructions.

Server environment (H100, verified 2026-11-05)
-------------------------------------------
From the repository root:

    bash hw4/setup_env.sh           # install/rebuild on the current host
    source hw4/activate_env.sh      # activate in each new Bash session
    cd hw4
    python cs285/scripts/run_hw4.py --help

The environment is <repo parent>/cs285-hw4-runtime/.venv (Python 3.10), on shared
dolphinfs storage, so it is built once and reused from every host. Override the
location with CS285_HW4_RUNTIME.
setup_env.sh uses uv and the internal pip.sankuai.com mirror. It requires
Python 3.10, a C++ compiler, and system EGL/OpenGL libraries (already present
on the configured host). Set CS285_HW4_INDEX_URL to use another package index.
The original requirements.txt is preserved. overrides.txt selects PyTorch
2.3.1 / CUDA 12.1 for H100 support; constraints.txt pins NumPy 1.23.5,
protobuf 3.19.6, Pillow 9.5.0, and compatible packaging tools.

activate_env.sh sets MUJOCO_GL=egl and MPLBACKEND=Agg for headless rendering.
The venv, caches, temporary files, and training logs live under
/workdir/cs285-hw4. hw4/data links to /workdir/cs285-hw4/data. Run setup on
each host: the repository is shared, but /workdir and its logs are host-local.
An existing hw4/data directory is preserved by setup rather than migrated.

Validated: pip check; CLI --help; CUDA forward/backward/Adam on H100;
random rollouts, RGB rendering, and TensorBoard scalar/video writing for
obstacles-cs285-v0, cheetah-cs285-v0, and reacher-cs285-v0.
No full training was run: the student TODOs remain. In particular, MBPO
still requires copying/completing the HW3 SAC implementation.

Small starter-code fixes allow environment validation: an explicit CEM
NotImplementedError replaces an empty loop body, SAC imports only when
MBPO is requested, rendering uses Gym 0.25's configured render mode, and
Reacher returns the complete RGB frame.

After implementing the assignment, for example:

    python cs285/scripts/run_hw4.py --config_file experiments/mpc/obstacles_1_iter.yaml
    tensorboard --logdir /workdir/cs285-hw4/data
