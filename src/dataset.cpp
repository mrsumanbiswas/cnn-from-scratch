#include "dataset.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

uint32_t read_be_u32(std::ifstream& in, const std::string& path) {
    uint32_t val = 0;
    if (!in.read(reinterpret_cast<char*>(&val), sizeof(val))) {
        throw std::runtime_error("Failed reading header from: " + path);
    }
    return __builtin_bswap32(val);
}

}  // namespace

Dataset load_mnist_idx(const std::string& images_path,
                       const std::string& labels_path,
                       int max_samples) {
    std::ifstream img_in(images_path, std::ios::binary);
    if (!img_in) {
        throw std::runtime_error("Cannot open MNIST images file: " + images_path);
    }
    std::ifstream lbl_in(labels_path, std::ios::binary);
    if (!lbl_in) {
        throw std::runtime_error("Cannot open MNIST labels file: " + labels_path);
    }

    const uint32_t img_magic = read_be_u32(img_in, images_path);
    const uint32_t num_images = read_be_u32(img_in, images_path);
    const uint32_t rows = read_be_u32(img_in, images_path);
    const uint32_t cols = read_be_u32(img_in, images_path);

    if (img_magic != 2051 || rows != 28 || cols != 28) {
        throw std::runtime_error("Invalid MNIST image IDX header in: " + images_path);
    }

    const uint32_t lbl_magic = read_be_u32(lbl_in, labels_path);
    const uint32_t num_labels = read_be_u32(lbl_in, labels_path);

    if (lbl_magic != 2049 || num_labels != num_images) {
        throw std::runtime_error("Invalid or mismatched MNIST label IDX header in: " + labels_path);
    }

    int count = static_cast<int>(num_images);
    if (max_samples > 0 && max_samples < count) {
        count = max_samples;
    }

    const size_t img_bytes = static_cast<size_t>(count) * rows * cols;
    std::vector<uint8_t> raw_pixels(img_bytes);
    if (!img_in.read(reinterpret_cast<char*>(raw_pixels.data()), static_cast<std::streamsize>(img_bytes))) {
        throw std::runtime_error("Truncated MNIST image data in: " + images_path);
    }

    std::vector<uint8_t> raw_labels(static_cast<size_t>(count));
    if (!lbl_in.read(reinterpret_cast<char*>(raw_labels.data()), static_cast<std::streamsize>(count))) {
        throw std::runtime_error("Truncated MNIST label data in: " + labels_path);
    }

    Dataset ds;
    ds.images = Tensor(count, 1, static_cast<int>(rows), static_cast<int>(cols));
    ds.labels.resize(static_cast<size_t>(count));

    constexpr float inv_255 = 1.0f / 255.0f;
    for (size_t i = 0; i < img_bytes; ++i) {
        ds.images[i] = static_cast<float>(raw_pixels[i]) * inv_255;
    }
    for (int i = 0; i < count; ++i) {
        ds.labels[i] = static_cast<int>(raw_labels[i]);
    }

    return ds;
}

void extract_batch(const Dataset& ds,
                   const std::vector<int>& indices,
                   int offset,
                   int batch_size,
                   Tensor& batch_x,
                   std::vector<int>& batch_y) {
    const int C = ds.images.c;
    const int H = ds.images.h;
    const int W = ds.images.w;
    const size_t sample_elems = static_cast<size_t>(C) * H * W;

    if (batch_x.n != batch_size || batch_x.c != C || batch_x.h != H || batch_x.w != W) {
        batch_x = Tensor(batch_size, C, H, W);
    }
    batch_y.resize(static_cast<size_t>(batch_size));

    for (int b = 0; b < batch_size; ++b) {
        const int src_idx = indices[offset + b];
        const float* src = ds.images.ptr() + static_cast<size_t>(src_idx) * sample_elems;
        float* dst = batch_x.ptr() + static_cast<size_t>(b) * sample_elems;
        std::memcpy(dst, src, sample_elems * sizeof(float));
        batch_y[b] = ds.labels[src_idx];
    }
}
