// INT32 clique kernel for CUDA: one device thread per vertex pair of a tile, running the
// tile_edge template of the CPU engine on 32-bit words. An error fails the whole run; nothing
// here falls back to the CPU.

#include <cuda_runtime.h>

#include <vector>

#include "orca5_simd_engine.hpp"

namespace orca5 {
namespace {

constexpr int kBlock = 256, kMaxGridHeight = 65535;

// Block row i of the grid handles the edges i < j of the tile graph.
__global__ void count_edges(const u32* bits, int rows, int row_words, i32 row_limit, i64* k4, i64* k5) {
  const int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < j && j < rows && (bits[i64{i} * row_words + j / 32] >> (j % 32) & 1u))
    tile_edge<PortableWords>(bits, row_words, row_limit, i, j, k4, k5);
}

bool failed(cudaError_t status) { return status != cudaSuccess; }

}  // namespace

extern "C" {

// Number of usable devices; 0 also when the driver is missing.
int orca5_cuda_devices(void) {
  int devices = 0;
  return failed(cudaGetDeviceCount(&devices)) ? 0 : devices;
}

// A TileCounts function.
int orca5_cuda_tile_counts(const u32* bits, i32 rows, i32 row_words, i32 row_limit, i64* k4, i64* k5) {
  if (row_limit < 1 || row_limit > partial_row_limit(i64{row_words} * 32)) return 1;
  if (rows < 1 || rows > kMaxGridHeight) return rows != 0;
  std::vector<i64> sums(2 * i64{rows});
  const std::size_t sum_bytes = sums.size() * sizeof(i64), bit_bytes = i64{rows} * row_words * sizeof(u32);
  char* device = nullptr;  // the totals, then the bit rows
  if (failed(cudaMalloc(&device, sum_bytes + bit_bytes))) return 2;
  i64* totals = reinterpret_cast<i64*>(device);
  u32* tile = reinterpret_cast<u32*>(device + sum_bytes);
  bool bad = failed(cudaMemset(totals, 0, sum_bytes)) ||
             failed(cudaMemcpy(tile, bits, bit_bytes, cudaMemcpyHostToDevice));
  if (!bad) {
    const dim3 grid((rows + kBlock - 1) / kBlock, rows);
    count_edges<<<grid, kBlock>>>(tile, rows, row_words, row_limit, totals, totals + rows);
    bad = failed(cudaGetLastError()) || failed(cudaMemcpy(sums.data(), totals, sum_bytes, cudaMemcpyDeviceToHost));
  }
  if (failed(cudaFree(device)) || bad) return 3;
  for (int i = 0; i < rows; ++i) k4[i] += sums[i], k5[i] += sums[rows + i];
  return 0;
}
}
}  // namespace orca5
