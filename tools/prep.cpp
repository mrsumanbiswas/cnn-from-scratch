// prep: decode Dogs-vs-Cats JPEGs once, resize to SxS, and write flat binaries
// so training never touches a JPEG.
//
// Usage: prep <image_dir> <out_dir> [size=128] [seed=42]
//
// Outputs (in out_dir):
//   train_u8.bin    N * 3 * S * S bytes, image-major, CHW within an image
//                   => the whole file is a flat NCHW uint8 tensor:
//                      offset = ((n*3 + c)*S + y)*S + x
//   labels.bin      N bytes, 0 = cat, 1 = dog
//   split_train.bin int32 indices into the N images (90%)
//   split_val.bin   int32 indices into the N images (10%)
//   meta.txt        human-readable summary

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return s;
}

bool is_image_file(const fs::path& p) {
    const std::string ext = lower(p.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png";
}

// "cat.123.jpg" -> 0, "dog.7.jpg" -> 1, anything else -> -1 (unlabeled, skipped)
int label_from_name(const fs::path& p) {
    const std::string name = lower(p.filename().string());
    if (name.rfind("cat", 0) == 0) return 0;
    if (name.rfind("dog", 0) == 0) return 1;
    return -1;
}

template <typename T>
void write_vec(const fs::path& path, const std::vector<T>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(T)));
    if (!f) {
        std::fprintf(stderr, "failed to write %s\n", path.string().c_str());
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <image_dir> <out_dir> [size=128] [seed=42]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const fs::path in_dir = argv[1];
    const fs::path out_dir = argv[2];
    const int S = (argc > 3) ? std::atoi(argv[3]) : 128;
    const unsigned seed = (argc > 4) ? static_cast<unsigned>(std::atoi(argv[4])) : 42u;
    if (S <= 0) {
        std::fprintf(stderr, "size must be positive\n");
        return EXIT_FAILURE;
    }

    // 1. Collect labeled image paths. Sorted so the output is deterministic.
    std::vector<fs::path> paths;
    int skipped_unlabeled = 0;
    for (const auto& entry : fs::recursive_directory_iterator(in_dir)) {
        if (!entry.is_regular_file() || !is_image_file(entry.path())) continue;
        if (label_from_name(entry.path()) < 0) {
            ++skipped_unlabeled;
            continue;
        }
        paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());
    std::printf("found %zu labeled images (%d unlabeled skipped)\n", paths.size(), skipped_unlabeled);
    if (paths.empty()) return EXIT_FAILURE;

    fs::create_directories(out_dir);
    std::ofstream img_out(out_dir / "train_u8.bin", std::ios::binary);

    // 2. Decode -> resize -> CHW -> stream to disk.
    const size_t plane = static_cast<size_t>(S) * S;
    std::vector<unsigned char> resized(plane * 3);  // HWC, straight from stb
    std::vector<unsigned char> chw(plane * 3);
    std::vector<uint8_t> labels;
    labels.reserve(paths.size());
    int skipped_broken = 0;

    for (size_t i = 0; i < paths.size(); ++i) {
        int w = 0, h = 0, ch = 0;
        // Force 3 channels (grayscale/RGBA files are converted to RGB).
        unsigned char* pixels = stbi_load(paths[i].string().c_str(), &w, &h, &ch, 3);
        if (!pixels) {
            std::fprintf(stderr, "skip broken: %s (%s)\n", paths[i].string().c_str(),
                         stbi_failure_reason());
            ++skipped_broken;
            continue;
        }
        // Squash to SxS (aspect ratio not preserved; random crops come later).
        unsigned char* ok = stbir_resize_uint8_linear(pixels, w, h, 0, resized.data(), S, S, 0, STBIR_RGB);
        stbi_image_free(pixels);
        if (!ok) {
            std::fprintf(stderr, "skip (resize failed): %s\n", paths[i].string().c_str());
            ++skipped_broken;
            continue;
        }

        // HWC interleaved (y*S + x)*3 + c  ->  planar CHW c*S*S + y*S + x
        for (size_t p = 0; p < plane; ++p)
            for (int c = 0; c < 3; ++c)
                chw[c * plane + p] = resized[p * 3 + c];

        img_out.write(reinterpret_cast<const char*>(chw.data()), static_cast<std::streamsize>(chw.size()));
        labels.push_back(static_cast<uint8_t>(label_from_name(paths[i])));

        if ((labels.size() % 2500) == 0) std::printf("  processed %zu / %zu\n", labels.size(), paths.size());
    }
    img_out.close();
    if (!img_out) {
        std::fprintf(stderr, "failed to write train_u8.bin\n");
        return EXIT_FAILURE;
    }

    // 3. Labels and a fixed-seed 90/10 split over the images that survived.
    const int N = static_cast<int>(labels.size());
    write_vec(out_dir / "labels.bin", labels);

    std::vector<int32_t> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    const int n_val = N / 10;
    std::vector<int32_t> val(idx.begin(), idx.begin() + n_val);
    std::vector<int32_t> train(idx.begin() + n_val, idx.end());
    write_vec(out_dir / "split_train.bin", train);
    write_vec(out_dir / "split_val.bin", val);

    int dogs = 0;
    for (uint8_t l : labels) dogs += l;

    std::ofstream meta(out_dir / "meta.txt");
    meta << "N " << N << "\nsize " << S << "\nchannels 3\ncats " << (N - dogs) << "\ndogs " << dogs
         << "\ntrain " << train.size() << "\nval " << val.size() << "\nseed " << seed
         << "\nskipped_broken " << skipped_broken << "\nskipped_unlabeled " << skipped_unlabeled << "\n";

    std::printf("done: N=%d (cats=%d dogs=%d) train=%zu val=%zu, %d broken skipped\n",
                N, N - dogs, dogs, train.size(), val.size(), skipped_broken);
    return 0;
}
