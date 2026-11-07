# LIBERO simulation in the Jetson roble environment

The installed simulator uses `montrealrobotics/LIBERO` because the homework
imports its `DenseRewardEnv`. The existing upstream `../LIBERO` checkout does
not provide that class. The course source is installed editable from
`../LIBERO-course`, at commit
`74e35a24b4b891b9184cebccc10892ea7dfdc21e` when installed.

Dependencies are recorded in `requirements-jetson-libero.txt`. Installation used:

```bash
conda activate roble
# Run from this repository’s root directory.
python -m pip install -c constraints-jetson.txt -r requirements-jetson-libero.txt
python -m pip install --no-deps --no-build-isolation -e ../LIBERO-course
```

MuJoCo 2.3.7 and robosuite 1.4.0 retain the APIs expected by the homework. The
MuJoCo, Numba, SciPy, and Matplotlib builds installed here are ARM64 wheels.
The existing Jetson Torch 2.8.0, torchvision 0.23.0, torchaudio 2.8.0, NumPy
1.26.1, and SymPy 1.14.0 remain at their original versions.

## Activate rendering settings

These settings have been saved specifically for `roble` using conda:

```text
MUJOCO_GL=egl
PYOPENGL_PLATFORM=egl
LIBERO_CONFIG_PATH=$CONDA_PREFIX/etc/libero
```

Reactivate an already-open terminal to apply them:

```bash
conda deactivate
conda activate roble
```

The LIBERO configuration at `$LIBERO_CONFIG_PATH/config.yaml` points to the
course checkout's bundled assets, BDDL task definitions, and initial states.
Environment settings belong to this Jetson's conda environment; copying the
source folder through Syncthing does not apply them to the laptop.

## Verify

Verified on this Jetson: both task checks passed, OpenGL reported
`NVIDIA Tegra Orin (nvgpu)/integrated`, the Torch CUDA operation passed, and
`pip check` reported no broken requirements.

```bash
# Run from this repository’s root directory.
python -m pip check
python scripts/check_libero_jetson.py
```

The check creates LIBERO spatial tasks 0 and 9, loads their bundled initial
states, takes three steps with zero actions, checks finite dense rewards and
camera observations, and writes `/tmp/libero-jetson-task-0.png` and
`/tmp/libero-jetson-task-9.png`. It also prints the OpenGL renderer and verifies
a Torch CUDA operation. Initial startup can take longer while Numba compiles.

LIBERO runs MuJoCo physics on the CPU and uses EGL/OpenGL for GPU camera
rendering. Torch uses CUDA for the learned policy. No display server is needed
for these offscreen camera observations.

The upstream Gym maintenance message and robosuite's missing private-macros
warning are expected with this older stack. They are not installation failures.
The optional robosuite private macro file is unnecessary for the check.

This verifies the simulator environment. Homework implementations, trained
checkpoints, and any Hugging Face datasets used by an experiment are separate.
