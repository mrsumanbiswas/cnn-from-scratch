# cnn-from-scratch: architecture

A CNN training engine in C++20 and CUDA with no ML libraries. This document describes how the pieces fit together and the reasoning behind the main decisions. Parts marked *planned* are not implemented yet.

---

## 1. Principles

- **Reference first.** Every layer exists as a plain CPU function in `ref/` before any GPU code. The reference is checked against finite differences, and every kernel is checked against the reference.
- **Never loosen a tolerance to make a test pass.** Gradient checks require a relative error under 1e-3 in `double`; GPU results must be within 1e-4 of the reference.
- **Simple over clever.** One thread per output element, no atomics in backward kernels, naive loops before tiled ones.

## 2. Tensors and indexing

All tensors are one flat `std::vector<T>` in **NCHW** order, never nested vectors:

```
index(n, c, y, x) = ((n * C + c) * H + y) * W + x
```

`BasicTensor<T>` (in `include/tensor.hpp`) carries `n, c, h, w` and this indexing. `Tensor` is `BasicTensor<float>` and is used for training and for anything the GPU sees. `TensorD` is `BasicTensor<double>` and is used only by the gradient check. A 2-D tensor (batch of vectors) is stored as `(N, features, 1, 1)`.

Weights follow the same convention: conv weights are `(Cout, Cin, Kh, Kw)`, linear weights are `(out, in)`, biases are `(out)`.

## 3. Reference layers and verification

`ref/` holds one file per layer: ReLU, Linear, Conv2D, MaxPool2D and softmax cross-entropy. Each exposes a forward and a backward function, declared as templates in `include/ref.hpp` and explicitly instantiated for `float` and `double` at the bottom of each `.cpp`.

Two kinds of tests protect them:

- **`tests/test_ref.cpp`:** tiny hand-computed cases (a 4x4 conv, a 4x4 max pool, an overflow-safe softmax). The expected values should be recomputed independently when a test fails.
- **`tests/gradcheck.cpp`:** central finite differences, `(L(w + h) - L(w - h)) / 2h` with h = 1e-3, compared with the analytic gradient using `|a - n| / max(|a| + |n|, 1e-8)`. It runs in `double`. In `float` the check is unreliable: nudging a weight by 1e-3 changes the loss by only a few dozen float ulps, so rounding noise swamps small gradients (a correct `Linear.dw` reported 1.2e-3). With `double`, the worst error is about 1e-7 (softmax-CE) and about 1e-11 or better elsewhere.

## 4. GPU kernels

Each `kernels/X.cu` mirrors `ref/X_ref.cpp`, and `include/kernels.cuh` declares plain host launchers that take device pointers. A launcher rounds the grid up to whole blocks (`ceil_div`) and every kernel starts with an `if (idx >= total) return;` guard.

| Kernel | Mapping | Notes |
|---|---|---|
| ReLU forward / backward | one thread per element | |
| Linear forward | one thread per `y[n][o]` | loops over input features |
| Conv2D forward | one thread per `y[n][oc][oh][ow]` | loop order `ic, kh, kw` matches the reference so float rounding agrees; zero padding by skipping out-of-range taps |
| MaxPool2D forward | one thread per output element | also writes the flat input index of the max, compared exactly in the tests |
| Backward kernels *(planned)* | `dx`: one thread per input element; `dw`: one thread per weight, looping over batch and positions | no `atomicAdd` |

The flat output index is turned back into coordinates with divides and modulos, for example for conv:

```
ow = idx % Wout
oh = (idx / Wout) % Hout
oc = (idx / (Wout * Hout)) % Cout
n  =  idx / (Wout * Hout * Cout)
```

`tests/test_kernels.cu` is the harness: random inputs at tiny, odd-shaped and large sizes, results downloaded and compared with the reference, non-zero exit code on any failure.

Softmax and cross-entropy stay on the host at first.

## 5. Data pipeline

`tools/prep.cpp` runs once, on a CPU machine, so that training never decodes a JPEG.

```
prep <image_dir> <out_dir> [size=128] [seed=42]
```

| File | Contents |
|---|---|
| `train_u8.bin` | `N * 3 * S * S` bytes. Image after image, each stored planar (all R, then all G, then all B). The whole file is a flat NCHW `uint8` tensor: `offset = ((n * 3 + c) * S + y) * S + x`. |
| `labels.bin` | `N` bytes, 0 = cat, 1 = dog |
| `split_train.bin`, `split_val.bin` | `int32` indices into the images. A seeded shuffle, the last 10% is validation (2,500 of 25,000). |
| `meta.txt` | N, size, class counts, split sizes, seed and how many files were skipped |

Files that fail to decode are logged and skipped, and the split is made over the images that survived. Images are squashed to the target size (aspect ratio is not preserved); random crops and flips come later during augmentation.

The plan is to load the whole `train_u8.bin` onto the GPU once and run augmentation there. *(planned)*

## 6. Network and training recipe (planned)

The v2 network targets 95% on a held-out split:

- Seven 3x3 conv layers, channels 32 -> 64 -> 128 -> 256, each followed by BatchNorm and ReLU, with max pooling after some of them.
- Global average pooling, dropout 0.5, then a linear 256 -> 2 layer.
- Adam, learning rate 1e-3, 2-epoch warmup then cosine decay, weight decay 5e-4 (not on BatchNorm or bias), batch 64, 60 epochs.
- Augmentation: random crop or scale, horizontal flip, brightness and contrast jitter of +-10%.

A smaller 4-block baseline without BatchNorm comes first, to confirm the training loop works.

## 7. Where things run

| Machine | Used for |
|---|---|
| Laptop (no NVIDIA GPU) | Reference layers, gradient checks, tiny MNIST, data prep tests |
| Kaggle CPU notebook | Dataset preparation, which costs no GPU quota |
| Kaggle GPU notebook (T4, sm_75) | Kernel tests and training |
| Modal A100 (sm_80), optional | A final run |

The Kaggle notebook only clones the repository, builds, runs and keeps outputs. All code lives in the repository.
