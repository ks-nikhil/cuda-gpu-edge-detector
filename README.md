# CUDA GPU Image Edge Detector

## Project overview

This project detects edges in a color image using the Sobel operator on an
NVIDIA GPU. It reads a binary PPM (`P6`) image, calculates grayscale intensity
inside a CUDA kernel, applies horizontal and vertical Sobel gradients, and
writes a binary PGM (`P5`) edge image.

The purpose is to demonstrate a practical GPU image-processing workload:
many output pixels can be calculated independently, so the work is divided
among CUDA threads.

## GPU concepts demonstrated

- CUDA kernel execution on an NVIDIA GPU.
- Two-dimensional thread blocks and grids.
- Device memory allocation with `cudaMalloc`.
- Host-to-device and device-to-host copies with `cudaMemcpy`.
- GPU execution timing with CUDA events.
- Boundary handling for image pixels.

Each CUDA thread calculates one output pixel. The kernel uses the 3x3 Sobel
operator to estimate horizontal and vertical intensity changes. If the
gradient magnitude is at least the chosen threshold, the output pixel is
white; otherwise it is black.

## Requirements

- NVIDIA GPU supported by the installed CUDA Toolkit.
- NVIDIA driver compatible with that CUDA Toolkit.
- CUDA Toolkit (`nvcc`).
- GNU Make and a C++17-capable host compiler.

No OpenCV or other third-party image library is required.

## Build

From the project root:

```bash
make
```

Or use the included script:

```bash
./run.sh
```

## Run

```bash
./cuda_edge_detector \
  --input data/sample.ppm \
  --output results/edges.pgm \
  --threshold 100
```

Arguments:

| Argument | Meaning |
|---|---|
| `--input` | Input binary PPM image (P6) |
| `--output` | Output binary PGM image (P5) |
| `--threshold` | Edge threshold from 0 to 1442; default is 100 |
| `--help` | Print usage |

A lower threshold marks more pixels as edges. A higher threshold marks only
stronger intensity changes.

## Output and proof of execution

A successful run prints the image dimensions, selected threshold, CUDA kernel
execution time, throughput in megapixels per second, and `Result: SUCCESS`.
The generated edge image is written to the output path.

For submission evidence, run the program in your CUDA environment and include:

- `results/run.log`
- `results/edges.pgm`
- A screenshot of the terminal showing the successful run
- Optionally, the original `data/sample.ppm` beside the generated result

Do not use a sample or fabricated log as execution proof. Generate these files
by running the program on a machine with a working NVIDIA CUDA environment.

## Clean

```bash
make clean
```

## Limitations

The input reader intentionally supports binary PPM (P6) images with an
8-bit maximum channel value of 255. The output is a binary grayscale PGM
(P5) image. This keeps file handling small and avoids additional dependencies.
