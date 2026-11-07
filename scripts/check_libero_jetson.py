"""Check LIBERO reset, bundled initial states, dense reward, EGL, and CUDA.

Run after activating roble: python scripts/check_libero_jetson.py
"""

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch
from PIL import Image
from OpenGL import GL

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import DenseRewardEnv


def main():
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    for task_id in (0, 9):
        task = suite.get_task(task_id)
        task_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        print(f"Creating LIBERO task {task_id}: {task.name}", flush=True)
        env = DenseRewardEnv(
            bddl_file_name=str(task_file),
            camera_heights=128,
            camera_widths=128,
        )
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(suite.get_task_init_states(task_id)[0])
            for _ in range(3):
                obs, reward, done, info = env.step(np.zeros(7, dtype=np.float32))
                assert np.isfinite(reward), reward
            image = obs["agentview_image"]
            assert image.shape == (128, 128, 3), image.shape
            assert image.dtype == np.uint8 and image.std() > 0, "Invalid camera image"
            assert np.isfinite(obs["robot0_eef_pos"]).all()
            output = Path(f"/tmp/libero-jetson-task-{task_id}.png")
            Image.fromarray(image[::-1]).save(output)
            print(f"PASS: reward={reward:.5f}, success={env.check_success()}, image={output}")
            print("GL vendor:", GL.glGetString(GL.GL_VENDOR))
            print("GL renderer:", GL.glGetString(GL.GL_RENDERER))
        finally:
            env.close()
    print("Torch:", torch.__version__, torch.__file__)
    assert torch.cuda.is_available(), "CUDA unavailable"
    print("CUDA:", torch.cuda.get_device_name(0), torch.ones(1, device="cuda"))
    print("LIBERO simulation, rendering, and CUDA checks passed.")


if __name__ == "__main__":
    main()
