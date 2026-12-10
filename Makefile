CUDA_PATH ?= /usr/local/cuda
NVCC := $(CUDA_PATH)/bin/nvcc
TARGET := cuda_edge_detector
SOURCE := src/cuda_edge_detector.cu

NVCC_FLAGS := -O2 -std=c++17 -lineinfo

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

run: $(TARGET)
	./$(TARGET) --input data/sample.ppm --output results/edges.pgm --threshold 100

clean:
	rm -f $(TARGET) results/edges.pgm
