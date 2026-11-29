#pragma once

#include <string>
#include <vector>
#include "tensor.hpp"

struct Dataset {
    Tensor images;            // (N, 1, 28, 28), normalized to [0.0f, 1.0f]
    std::vector<int> labels;  // length N, values in [0, 9]

    int size() const { return images.n; }
};

// Loads MNIST IDX image + label files; pass max_samples > 0 to load only a prefix subset
Dataset load_mnist_idx(const std::string& images_path,
                       const std::string& labels_path,
                       int max_samples = -1);

// Copies a mini-batch of indices [indices[offset ... offset + batch_size - 1]]
void extract_batch(const Dataset& ds,
                   const std::vector<int>& indices,
                   int offset,
                   int batch_size,
                   Tensor& batch_x,
                   std::vector<int>& batch_y);
