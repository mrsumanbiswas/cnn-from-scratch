# Devlog

## M0–M1: setup and CPU reference (Nov 2026)

- Repo skeleton, vendored stb headers, Makefile, flat-NCHW `Tensor`, CUDA error-check utils; vector-add sanity check on a Kaggle T4.
- CPU reference layers: ReLU, Linear, Conv2D (pad/stride), MaxPool2D, softmax + cross-entropy, each with hand-computed tiny-case tests (`tests/test_ref.cpp`).
- Tiny CPU MNIST run (subset): train accuracy reaches 100%, val ~96-97%, loss falls steadily.

### Lesson: a gradient check in float can fail on a correct gradient

The first gradcheck (float tensors, h=1e-3) reported `Linear.dw` at 1.2e-3 relative error, just over the 1e-3 limit. The gradient was fine. Nudging a weight by 1e-3 changes the loss by ~5e-6, which is only a few dozen float ulps, so rounding noise in the numerical derivative dominated on small gradient entries.

Fix: `Tensor` became `BasicTensor<T>` and the reference layers became templates instantiated for `float` and `double`. Gradcheck runs the same code in `double`; training and GPU kernels stay `float`. Worst relative error is now ~8e-8 (softmax-CE) and ~1e-11 or better elsewhere. The tolerance was not loosened.

### Lesson: hand-computed test expectations can be the wrong side

`test_conv2d_4x4` aborted with `actual=14.5, expected=15.5`. Recomputing the conv (and the `dx`/`dw` grids) with numpy showed the reference was right and five cells of the hand-written grid plus two `dw` corners were wrong. Check the expected values independently before touching the code under test.

## M2: data prep

`tools/prep.cpp` decodes every Dogs-vs-Cats image once and writes flat binaries, so training never touches a JPEG.

- Label comes from the filename prefix (`cat*` = 0, `dog*` = 1); other files are skipped.
- stb decodes to RGB (grayscale/RGBA are converted), stb_image_resize2 squashes to 128x128, and the pixels are rewritten HWC -> planar CHW so `train_u8.bin` is directly a flat NCHW uint8 tensor.
- Broken files are logged and skipped. The 90/10 split is a seeded shuffle over the images that survived.
- Tested on a synthetic set (red "cats", blue "dogs", one corrupt JPEG, one grayscale, one unlabeled): sizes, label order, channel planes, split disjointness and run-to-run determinism all check out, and the ASan/UBSan build is clean.

## M3: GPU kernels (in progress)

- #9 harness: `tests/test_kernels.cu` runs each kernel on random inputs at several sizes (1, 7, 256, 1000003 elements: tiny, non-multiple of the block size, exactly one block, large and odd), downloads the result and compares it with the CPU reference at 1e-4 absolute. NaN/Inf always fails.
- ReLU forward/backward is the first kernel (one thread per element). `make gpu` now links the reference sources into `test_kernels`.
- No local `nvcc`, so the harness logic was checked on the laptop by compiling it against stubbed CUDA calls and CPU stand-ins for the kernels; a deliberately broken stand-in is caught. The real GPU run happens on Kaggle.
- #10 forward kernels written: linear, conv2d, maxpool (one thread per output element, no atomics; conv uses the same `ic,kh,kw` loop order as the reference so float rounding agrees; maxpool also returns the flat argmax and the harness compares it exactly). The real kernel bodies were run on the laptop by rewriting each `<<<grid, block>>>` launch into a CPU loop over blocks and threads; this validates the indexing math, not CUDA compilation or the GPU itself.
