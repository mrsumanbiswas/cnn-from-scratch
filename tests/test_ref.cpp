#include "tensor.hpp"
#include <cassert>
#include <cstdio>

int main() {
    Tensor t(2, 3, 4, 4, 1.0f);
    assert(t.numel() == 96);
    t.at(1, 2, 3, 3) = 7.5f;
    assert(t.data[95] == 7.5f);
    std::printf("[test_ref] Tensor layout check passed.\n");
    return 0;
}
