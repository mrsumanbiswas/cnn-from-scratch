CXX      ?= g++
NVCC     ?= nvcc
ARCH     ?= sm_75

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Iinclude -Ithird_party
DBGFLAGS := -std=c++17 -O0 -g -fsanitize=address,undefined -Wall -Wextra -Iinclude -Ithird_party
NVFLAGS  := -std=c++17 -O3 -arch=$(ARCH) -Iinclude -Ithird_party

BUILD_DIR := build

REF_SRCS  := $(wildcard ref/*.cpp)

.PHONY: all cpu gpu debug test prep train clean

all: cpu

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Stage 1: CPU reference + gradient check & hand-checked tests
cpu: $(BUILD_DIR)
	@echo "[cpu] Compiling reference tests..."
	$(CXX) $(CXXFLAGS) tests/test_ref.cpp $(REF_SRCS) -o $(BUILD_DIR)/test_ref
	$(CXX) $(CXXFLAGS) tests/gradcheck.cpp $(REF_SRCS) -o $(BUILD_DIR)/gradcheck

debug: $(BUILD_DIR)
	@echo "[debug] Compiling with ASan + UBSan..."
	$(CXX) $(DBGFLAGS) tests/test_ref.cpp $(REF_SRCS) -o $(BUILD_DIR)/test_ref_dbg
	$(CXX) $(DBGFLAGS) tests/gradcheck.cpp $(REF_SRCS) -o $(BUILD_DIR)/gradcheck_dbg

# Stage 2+: GPU kernel parity tests (Kaggle T4: ARCH=sm_75, A100: ARCH=sm_80, H100: ARCH=sm_90)
gpu: $(BUILD_DIR)
	@echo "[gpu] Compiling CUDA kernel parity suite ($(ARCH))..."
	$(NVCC) $(NVFLAGS) tests/test_kernels.cu $(REF_SRCS) $(wildcard kernels/*.cu) -o $(BUILD_DIR)/test_kernels

test: cpu
	./$(BUILD_DIR)/test_ref
	./$(BUILD_DIR)/gradcheck

prep: $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tools/prep.cpp -o $(BUILD_DIR)/prep

train: $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) src/train.cpp src/layers.cpp src/model.cpp src/dataset.cpp src/metrics.cpp $(wildcard kernels/*.cu) -o $(BUILD_DIR)/train

clean:
	rm -rf $(BUILD_DIR)/*
