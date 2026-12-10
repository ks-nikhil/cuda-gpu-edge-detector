#include <cuda_runtime.h>

#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};

void CheckCuda(cudaError_t status, const char* message) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(message) + ": " +
                             cudaGetErrorString(status));
  }
}

std::string ReadPpmToken(std::istream& input) {
  std::string token;
  char ch = 0;

  while (input.get(ch)) {
    if (ch == '#') {
      input.ignore(100000, '\n');
      continue;
    }
    if (!std::isspace(static_cast<unsigned char>(ch))) {
      token.push_back(ch);
      break;
    }
  }

  while (input.get(ch)) {
    if (std::isspace(static_cast<unsigned char>(ch))) {
      break;
    }
    token.push_back(ch);
  }
  return token;
}

Image LoadPpm(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open input image: " + path);
  }

  if (ReadPpmToken(input) != "P6") {
    throw std::runtime_error("Input must be a binary PPM (P6) image.");
  }

  Image image;
  image.width = std::stoi(ReadPpmToken(input));
  image.height = std::stoi(ReadPpmToken(input));
  const int max_value = std::stoi(ReadPpmToken(input));

  if (image.width <= 0 || image.height <= 0 || max_value != 255) {
    throw std::runtime_error("Invalid PPM dimensions or max value.");
  }

  const std::size_t pixel_count =
      static_cast<std::size_t>(image.width) * image.height;
  image.pixels.resize(pixel_count * 3);
  input.read(reinterpret_cast<char*>(image.pixels.data()),
             static_cast<std::streamsize>(image.pixels.size()));

  if (!input) {
    throw std::runtime_error("Input image data is incomplete.");
  }
  return image;
}

void SavePgm(const std::string& path, int width, int height,
             const std::vector<unsigned char>& pixels) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("Cannot create output image: " + path);
  }
  output << "P5\n" << width << " " << height << "\n255\n";
  output.write(reinterpret_cast<const char*>(pixels.data()),
               static_cast<std::streamsize>(pixels.size()));
  if (!output) {
    throw std::runtime_error("Failed while writing output image.");
  }
}

__device__ unsigned char GrayAt(const unsigned char* rgb, int x, int y,
                                int width, int height) {
  x = max(0, min(x, width - 1));
  y = max(0, min(y, height - 1));
  const int index = (y * width + x) * 3;
  const float gray = 0.299f * rgb[index] +
                     0.587f * rgb[index + 1] +
                     0.114f * rgb[index + 2];
  return static_cast<unsigned char>(gray);
}

__global__ void SobelEdgeKernel(const unsigned char* input,
                                unsigned char* output, int width,
                                int height, int threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) {
    return;
  }

  const int top_left = GrayAt(input, x - 1, y - 1, width, height);
  const int top = GrayAt(input, x, y - 1, width, height);
  const int top_right = GrayAt(input, x + 1, y - 1, width, height);
  const int left = GrayAt(input, x - 1, y, width, height);
  const int right = GrayAt(input, x + 1, y, width, height);
  const int bottom_left = GrayAt(input, x - 1, y + 1, width, height);
  const int bottom = GrayAt(input, x, y + 1, width, height);
  const int bottom_right = GrayAt(input, x + 1, y + 1, width, height);

  const int gx = -top_left + top_right - 2 * left + 2 * right -
                 bottom_left + bottom_right;
  const int gy = -top_left - 2 * top - top_right + bottom_left +
                 2 * bottom + bottom_right;

  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  output[y * width + x] = (magnitude >= threshold) ? 255 : 0;
}

struct Options {
  std::string input_path;
  std::string output_path;
  int threshold = 100;
};

Options ParseArguments(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--input" && i + 1 < argc) {
      options.input_path = argv[++i];
    } else if (argument == "--output" && i + 1 < argc) {
      options.output_path = argv[++i];
    } else if (argument == "--threshold" && i + 1 < argc) {
      options.threshold = std::stoi(argv[++i]);
    } else if (argument == "--help") {
      std::cout << "Usage: " << argv[0]
                << " --input input.ppm --output edges.pgm"
                   " [--threshold 0-1442]\n";
      std::exit(EXIT_SUCCESS);
    } else {
      throw std::runtime_error("Unknown or incomplete argument: " + argument);
    }
  }

  if (options.input_path.empty() || options.output_path.empty()) {
    throw std::runtime_error(
        "Both --input and --output are required. Use --help for usage.");
  }
  if (options.threshold < 0 || options.threshold > 1442) {
    throw std::runtime_error("Threshold must be between 0 and 1442.");
  }
  return options;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseArguments(argc, argv);
    const Image image = LoadPpm(options.input_path);
    const std::size_t input_bytes = image.pixels.size();
    const std::size_t output_bytes =
        static_cast<std::size_t>(image.width) * image.height;

    unsigned char* device_input = nullptr;
    unsigned char* device_output = nullptr;
    std::vector<unsigned char> output(output_bytes);

    CheckCuda(cudaMalloc(&device_input, input_bytes), "Allocate input");
    CheckCuda(cudaMalloc(&device_output, output_bytes), "Allocate output");

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    CheckCuda(cudaEventCreate(&start_event), "Create start event");
    CheckCuda(cudaEventCreate(&stop_event), "Create stop event");

    CheckCuda(cudaMemcpy(device_input, image.pixels.data(), input_bytes,
                         cudaMemcpyHostToDevice),
              "Copy image to GPU");

    const dim3 block(16, 16);
    const dim3 grid((image.width + block.x - 1) / block.x,
                    (image.height + block.y - 1) / block.y);

    CheckCuda(cudaEventRecord(start_event), "Record start event");
    SobelEdgeKernel<<<grid, block>>>(device_input, device_output, image.width,
                                     image.height, options.threshold);
    CheckCuda(cudaGetLastError(), "Launch Sobel kernel");
    CheckCuda(cudaEventRecord(stop_event), "Record stop event");
    CheckCuda(cudaEventSynchronize(stop_event), "Wait for Sobel kernel");

    float elapsed_ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event),
              "Measure kernel time");

    CheckCuda(cudaMemcpy(output.data(), device_output, output_bytes,
                         cudaMemcpyDeviceToHost),
              "Copy result from GPU");

    SavePgm(options.output_path, image.width, image.height, output);

    const double megapixels =
        static_cast<double>(image.width) * image.height / 1.0e6;
    const double throughput =
        (elapsed_ms > 0.0f) ? megapixels / (elapsed_ms / 1000.0) : 0.0;

    std::cout << "Input image: " << options.input_path << "\n"
              << "Output image: " << options.output_path << "\n"
              << "Dimensions: " << image.width << " x " << image.height
              << "\n"
              << "Threshold: " << options.threshold << "\n"
              << "GPU kernel time: " << elapsed_ms << " ms\n"
              << "Kernel throughput: " << throughput << " megapixels/s\n"
              << "Result: SUCCESS\n";

    CheckCuda(cudaEventDestroy(start_event), "Destroy start event");
    CheckCuda(cudaEventDestroy(stop_event), "Destroy stop event");
    CheckCuda(cudaFree(device_input), "Free input buffer");
    CheckCuda(cudaFree(device_output), "Free output buffer");
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return EXIT_FAILURE;
  }
}
