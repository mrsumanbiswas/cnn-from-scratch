# Contributing to cnn-from-scratch

Thanks for your interest! This is a learning project: a CNN engine built layer by layer in C++20 and CUDA. Bug reports, review comments and small fixes are all welcome.

## Set up

You need `g++` (C++20) and `make`. The CPU side needs nothing else. For GPU work you need the CUDA toolkit; without an NVIDIA GPU you can still develop and test everything on the CPU and run the kernels in a Kaggle notebook (see [notebooks/kaggle_dev.ipynb](notebooks/kaggle_dev.ipynb)).

```bash
git clone https://github.com/<you>/cnn-from-scratch.git
cd cnn-from-scratch
make test            # reference tests + finite-difference gradient check
make debug           # same tests under AddressSanitizer and UBSan
```

## The rules

1. **The CPU reference is the source of truth.** A new layer starts in `ref/` with a tiny hand-computed test in `tests/test_ref.cpp` and a finite-difference check in `tests/gradcheck.cpp`.
2. **Don't loosen tolerances.** Gradient checks run in `double` (h = 1e-3, relative error under 1e-3). GPU kernels must match the reference within 1e-4. If a kernel disagrees, fix the kernel.
3. **Verify expected values independently.** If a hand-computed test fails, recompute it with a script before changing the code under test; the test is wrong as often as the code.
4. **Flat NCHW layout** (`((n*C + c)*H + y)*W + x`) in a single flat buffer. Comment the indexing math.
5. **Keep it simple and readable** over clever. Backward kernels avoid `atomicAdd`.
6. **Test small first:** batch 2 with 4x4 images, then a few odd sizes, then a large size. Run `compute-sanitizer` once on each new kernel.

## Pull requests

- One logical change per commit, with messages like `feat(ref): conv2d forward/backward`, `fix(test): ...`, `build: ...`, `docs: ...`.
- Run `make test` before opening a PR, and include the output of `./build/test_kernels` if you touched a kernel.
- Add an entry to [docs/devlog.md](docs/devlog.md) when a block of work is finished.
