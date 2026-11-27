CXX       ?= g++
NVCC      ?= nvcc
ARCH      ?= sm_75

INCFLAGS  := -Iinclude -Ithird_party
CXXFLAGS  := -std=c++20 -O3 -Wall -Wextra -Wpedantic $(INCFLAGS)
DBGFLAGS  := -std=c++20 -O0 -g -fsanitize=address,undefined -Wall -Wextra -Wpedantic $(INCFLAGS)
NVFLAGS   := -std=c++20 -O3 -arch=$(ARCH) $(INCFLAGS)

BUILD_DIR := build
REF_SRCS  := $(wildcard ref/*.cpp)
KERN_SRCS := $(wildcard kernels/*.cu)

.PHONY: all cpu gpu debug prep test train clean

all: cpu

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

cpu: $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_ref.cpp $(REF_SRCS) -o $(BUILD_DIR)/test_ref
	$(CXX) $(CXXFLAGS) tests/gradcheck.cpp $(REF_SRCS) -o $(BUILD_DIR)/gradcheck

debug: $(BUILD_DIR)
	$(CXX) $(DBGFLAGS) tests/test_ref.cpp $(REF_SRCS) -o $(BUILD_DIR)/test_ref_dbg
	$(CXX) $(DBGFLAGS) tests/gradcheck.cpp $(REF_SRCS) -o $(BUILD_DIR)/gradcheck_dbg

gpu: $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) tests/test_kernels.cu $(REF_SRCS) $(KERN_SRCS) -o $(BUILD_DIR)/test_kernels

prep: $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tools/prep.cpp -o $(BUILD_DIR)/prep

train: $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) src/train.cpp src/layers.cpp src/model.cpp src/dataset.cpp src/metrics.cpp $(KERN_SRCS) -o $(BUILD_DIR)/train

test: cpu
	./$(BUILD_DIR)/test_ref
	./$(BUILD_DIR)/gradcheck

clean:
	rm -rf $(BUILD_DIR)/*
