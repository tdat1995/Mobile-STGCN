# Environment

The reference environment uses 64-bit Linux, Python 3.9.20, PyTorch 2.4.1 with CUDA 12.1, Triton 3.0.0 and NumPy 1.24.4. The pinned packages are in [requirements.txt](requirements.txt). Use a CUDA-capable NVIDIA GPU with a compatible driver for training and timing. TorchInductor needs a C/C++ toolchain including GCC and G++. The PyTorch wheels supply the CUDA runtime.

From the repository root, create a new environment and check it before running the scripts.

```bash
conda create -n mobilestgcn-paper python=3.9.20 pip -y
conda activate mobilestgcn-paper
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python -m unittest discover -s tests -v
```

Use the same environment for preprocessing, training, evaluation and the benchmark. On memory-constrained hosts these settings limit concurrent CPU work and delay loading CUDA modules until first use.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 CUDA_MODULE_LOADING=LAZY
```

The dataset loader reads an entire annotation pickle into host memory before selecting the requested split. Use `--workers 1` or `--workers 0` for evaluation if memory is limited. A different worker count changes the training augmentation stream. For compiled evaluation on small machines, run one model and split at a time. Compilation on the first invocation can take several minutes.

Use `python evaluate.py --device cpu` with the usual data and model options for an FP32 functionality check. The paper's accuracy evaluation uses CUDA FP16 autocast. Results can vary slightly with the GPU, compiler, and precision, especially for close class scores.
