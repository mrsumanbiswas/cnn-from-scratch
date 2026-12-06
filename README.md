[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue?style=flat-square&logo=cplusplus)
![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%7C%20sm__80-76b900?style=flat-square&logo=nvidia)

---

# cnn-from-scratch

A convolutional neural network training and inference engine written from scratch in C++20 and raw CUDA. There is no PyTorch, LibTorch, cuBLAS or cuDNN: the only dependencies are the C++ standard library and the single-header [stb](https://github.com/nothings/stb) libraries. The target task is the Kaggle **Dogs vs Cats** dataset (25,000 images, 128x128x3).

The project is built one small step at a time. Every layer is first written as a plain CPU reference and checked against finite differences. Every GPU kernel must then match that reference before anything is trained with it.

## Features

- **CPU reference layers:** ReLU, Linear, Conv2D (padding and stride), MaxPool2D and softmax cross-entropy, each with forward and backward passes. The reference is the source of truth for everything else.
- **Gradient checking:** Every reference layer is checked against central finite differences in `double` precision (h = 1e-3, relative error under 1e-3). The layers are templates, so the same code runs in `float` for training and `double` for checking.
- **GPU kernels:** One thread per output element for forward passes. Backward kernels are planned without `atomicAdd` (one thread per weight, looping over batch and positions).
- **GPU-vs-reference test harness:** Each kernel runs on random inputs at tiny, odd and large sizes, and must match the reference within 1e-4. NaN or Inf always fails.
- **Data prep tool:** Decodes the images once, skips broken files, resizes to 128x128 and writes flat uint8 binaries plus a fixed-seed 90/10 split, so training never decodes a JPEG.
- **CPU MNIST training:** A small CNN trains on an MNIST subset with plain SGD, as an end-to-end check of the reference layers.

See [Status](#status) for what is done and what is planned (BatchNorm, Adam, dropout, global average pooling, GPU augmentation, the full training runs).

## Tech Stack

| Layer | Technology |
|---|---|
| Language | C++20 (g++), CUDA C++ (nvcc) |
| GPU targets | sm_75 (Kaggle T4), sm_80 (A100, optional) |
| Image I/O | stb_image, stb_image_resize2, stb_image_write (vendored in `third_party/`) |
| Build | Make |
| Where it runs | Laptop (CPU reference and tests), Kaggle notebooks (GPU tests and training) |

## Getting Started

You need `g++` with C++20 support and `make`. The GPU parts also need the CUDA toolkit (`nvcc`); if you have no NVIDIA GPU, everything on the CPU side still works.

```bash
git clone https://github.com/mrsumanbiswas/cnn-from-scratch.git
cd cnn-from-scratch

make cpu      # builds test_ref, gradcheck and train_cpu
make test     # runs the reference tests and the gradient check
```

Expected output ends with `[gradcheck] All reference layers passed finite-difference check in double (< 1e-3)!`.

### Tiny CPU MNIST run

Put the four MNIST IDX files in `data/mnist/` (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`), then:

```bash
./build/train_cpu
```

It trains on 2,000 images and prints loss and accuracy per epoch.

### Preparing Dogs vs Cats

```bash
make prep
./build/prep <image_dir> <out_dir> [size=128] [seed=42]
```

The tool scans `<image_dir>` recursively, takes the label from the filename (`cat*` = 0, `dog*` = 1) and skips everything else. It writes `train_u8.bin`, `labels.bin`, `split_train.bin`, `split_val.bin` and `meta.txt` to `<out_dir>`. The file formats are described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#5-data-pipeline).

### GPU tests (needs `nvcc`)

```bash
make gpu ARCH=sm_75    # ARCH defaults to sm_75
./build/test_kernels
```

`make debug` builds the reference tests with AddressSanitizer and UBSan. Run `compute-sanitizer ./build/test_kernels` once for every new kernel.

## Running on Kaggle

The GPU work runs in Kaggle notebooks. [notebooks/kaggle_dev.ipynb](notebooks/kaggle_dev.ipynb) is a runner only: it clones the repository, builds, runs the tests and the sanitizer, and keeps outputs in `/kaggle/working`. No project code is written in the notebook. The loop is: edit locally, run `make test`, `git push`, then re-run the notebook.

## Status

| Milestone | Scope | State |
|---|---|---|
| M0 Setup | Skeleton, Makefile, `Tensor`, CUDA utils, vector add on a T4 | Done |
| M1 CPU reference | ReLU, Linear, Conv2D, MaxPool, softmax-CE, gradcheck, tiny MNIST | Done |
| M2 Data | `tools/prep.cpp` | Done (tested on synthetic data) |
| M3 GPU kernels | Test harness, forward kernels, backward kernels | In progress: forward kernels written, waiting for a GPU run |
| M4 First training | Training loop with SGD, GPU MNIST (97%+), Dogs vs Cats baseline (about 85%) | Planned |
| M5 Accuracy | BatchNorm, Adam, dropout, GAP, GPU augmentation, 60-epoch runs, predict tool | Planned |

Goals: reach about 85% on Dogs vs Cats with the baseline, 90-92% with BatchNorm, Adam and augmentation, and 95%+ as a stretch on a held-out 2,500-image split. No accuracy numbers for Dogs vs Cats are claimed yet. The running notes are in [docs/devlog.md](docs/devlog.md).

## Project Structure

```
cnn-from-scratch/
├── include/
│   ├── tensor.hpp            # Flat NCHW BasicTensor<T> (Tensor = float, TensorD = double)
│   ├── ref.hpp               # Reference layer declarations (templates)
│   ├── cuda_utils.cuh        # CUDA_CHECK, DeviceBuffer<T>, ceil_div
│   ├── kernels.cuh           # Host-callable GPU kernel launchers
│   └── dataset.hpp           # MNIST IDX loader and mini-batch helper
├── ref/                      # CPU reference layers (source of truth)
├── kernels/                  # CUDA kernels; each X.cu mirrors ref/X_ref.cpp
├── src/                      # dataset loader and the CPU MNIST trainer
├── tools/prep.cpp            # Dogs vs Cats preprocessing
├── tests/
│   ├── test_ref.cpp          # Hand-computed tiny cases for the reference layers
│   ├── gradcheck.cpp         # Finite-difference gradient check (double)
│   └── test_kernels.cu       # GPU-vs-reference harness
├── notebooks/                # Kaggle runner notebook
├── third_party/              # stb headers
├── docs/
│   ├── ARCHITECTURE.md       # Design and indexing math
│   └── devlog.md             # Running notes, one entry per block
├── Makefile
├── CONTRIBUTING.md
└── LICENSE
```

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the rules that keep the reference and the kernels honest.

## License

Licensed under the MIT License. See [LICENSE](LICENSE) for details.
