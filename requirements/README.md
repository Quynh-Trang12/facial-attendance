# Dependency profiles

For the current app, install one platform-specific Torch profile first, then the root `requirements.txt`. Do not install every requirements file together. Full commands are in [setup](../docs/setup.md).

| File | Purpose |
| --- | --- |
| [requirements.txt](../requirements.txt) | Shared current dependencies, including OpenCV 5. |
| [requirements-cpu.txt](../requirements-cpu.txt) | CPU Torch wheels for Linux/Windows. Apple Silicon uses the shared file from PyPI. |
| [requirements-cuda.txt](../requirements-cuda.txt) | CUDA 13.0 Torch wheels for supported NVIDIA hosts. |
| [requirements-detector-cuda.txt](../requirements-detector-cuda.txt) | Optional ONNX Runtime CUDA detector backend, installed into a compatible existing CUDA environment. |
| [requirements.lock](../requirements.lock) | Historical Linux/CUDA 12.6 environment snapshot, not a portable install recipe. |

## Historical isolated environments

The four profiles in [legacy](legacy/) preserve earlier SYS-05/UI-04 setups with OpenCV 4. They are not add-ons for the current OpenCV 5 environment. GUI pins are defined once; UI-04 includes the GUI profile and adds Torch, and UI-03 includes UI-04 and adds TorchVision. The Haar target-only profile stays separate because its command deliberately uses `--no-deps --target`.

Use the old guide's isolation flags if reproducing a historical experiment. None of these profiles changes the current runtime pins or selected model weights.
