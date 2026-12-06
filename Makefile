CXX       := g++
NVCC      := nvcc
CXXFLAGS  := -std=c++20 -O3 -Wall -Wextra -Wpedantic -Iinclude -Ithird_party
DBGFLAGS  := -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Wpedantic -Iinclude -Ithird_party
ARCH      ?= sm_75
NVCCFLAGS := -std=c++20 -O3 -lineinfo -arch=$(ARCH) -Iinclude -Ithird_party

REF_SRCS     := $(wildcard ref/*.cpp)
DATASET_SRCS := src/dataset.cpp
CUDA_SRCS    := $(wildcard kernels/*.cu)

.PHONY: all cpu prep debug gpu test clean

all: cpu

cpu: build/test_ref build/gradcheck build/train_cpu

build/test_ref: tests/test_ref.cpp $(REF_SRCS) | build
	$(CXX) $(CXXFLAGS) $^ -o $@

build/gradcheck: tests/gradcheck.cpp $(REF_SRCS) | build
	$(CXX) $(CXXFLAGS) $^ -o $@

build/train_cpu: src/train_cpu.cpp $(DATASET_SRCS) $(REF_SRCS) | build
	$(CXX) $(CXXFLAGS) $^ -o $@

prep: build/prep

build/prep: tools/prep.cpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

debug: build/test_ref_dbg build/gradcheck_dbg

build/test_ref_dbg: tests/test_ref.cpp $(REF_SRCS) | build
	$(CXX) $(DBGFLAGS) $^ -o $@

build/gradcheck_dbg: tests/gradcheck.cpp $(REF_SRCS) | build
	$(CXX) $(DBGFLAGS) $^ -o $@

gpu: build/test_kernels

build/test_kernels: tests/test_kernels.cu $(CUDA_SRCS) $(REF_SRCS) | build
	$(NVCC) $(NVCCFLAGS) $^ -o $@

test: cpu
	./build/test_ref
	./build/gradcheck

build:
	mkdir -p build

clean:
	rm -rf build/*
