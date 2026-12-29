// Dense bit-adjacency of a vertex list, and the AND + POPCNT kernels that run on it.
//
// A row is stored as tiles of 64, 128 or 256 bits, so a list longer than one tile uses several
// and is never truncated. A 256 x 256 tile takes 8192 bytes. The kernels are templates over the
// word type: 64-bit in the CPU engine, 32-bit in the CUDA unit.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ORCA5_HD __host__ __device__
#else
#define ORCA5_HD __attribute__((always_inline))  // lets callers with a target attribute absorb it
#include <vector>
#endif

namespace orca5 {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

ORCA5_HD inline int popcount_word(u64 x) {
#if defined(__CUDA_ARCH__)
  return __popcll(x);
#else
  return __builtin_popcountll(x);
#endif
}

ORCA5_HD inline int lowest_bit(u64 x) {
#if defined(__CUDA_ARCH__)
  return __ffsll(x) - 1;
#else
  return __builtin_ctzll(x);
#endif
}

ORCA5_HD inline void add_total(i64& total, i64 count) {
#if defined(__CUDA_ARCH__)
  atomicAdd(reinterpret_cast<unsigned long long*>(&total), count);
#else
  total += count;
#endif
}

// How many rows may be added into one signed 32-bit partial when each contributes at most
// `row_bits`: limit * row_bits <= 2^31 - 1.
ORCA5_HD constexpr i32 partial_row_limit(i64 row_bits) {
  return INT32_MAX / (row_bits < 1 ? 1 : row_bits);
}

struct PortableWords {
  // Popcount of a & b.
  template <class Word>
  ORCA5_HD static i32 and2(const Word* a, const Word* b, int words) {
    return and3(a, b, b, words);
  }
  // Popcount of a & b & c.
  template <class Word>
  ORCA5_HD static i32 and3(const Word* a, const Word* b, const Word* c, int words) {
    i32 total = 0;
    int w = 0;
    for (; w + 4 <= words; w += 4)
      total += popcount_word(a[w] & b[w] & c[w]) + popcount_word(a[w + 1] & b[w + 1] & c[w + 1]) +
               popcount_word(a[w + 2] & b[w + 2] & c[w + 2]) + popcount_word(a[w + 3] & b[w + 3] & c[w + 3]);
    for (; w < words; ++w) total += popcount_word(a[w] & b[w] & c[w]);
    return total;
  }
};

// Work for one edge i < j of the tile graph. Over all edges, k4 receives twice the triangles of
// the tile graph at each row, and k5 three times its K4. Partials are 32-bit, cover at most
// `row_limit` rows, and are widened to 64 bits by add_total.
template <class Ops, class Word>
ORCA5_HD inline void tile_edge(const Word* bits, int row_words, i32 row_limit, int i, int j, i64* k4, i64* k5) {
  constexpr int kBits = 8 * sizeof(Word);
  const Word* a = bits + i64{i} * row_words;
  const Word* b = bits + i64{j} * row_words;
  const i32 shared = Ops::and3(a, b, b, row_words);
  if (shared == 0) return;
  add_total(k4[i], shared), add_total(k4[j], shared);
  if (shared < 2) return;
  i32 partial = 0, rows = 0;
  for (int w = j / kBits; w < row_words; ++w) {
    Word rest = a[w] & b[w];
    if (w == j / kBits) rest &= ~Word{0} << (j % kBits);  // rows after j only
    for (; rest; rest &= rest - 1) {
      const int k = w * kBits + lowest_bit(rest);
      const i32 seen = Ops::and3(a, b, bits + i64{k} * row_words, row_words);
      if (seen) add_total(k5[k], seen);
      partial += seen;
      if (++rows < row_limit) continue;
      add_total(k5[i], partial), add_total(k5[j], partial);
      partial = rows = 0;
    }
  }
  if (partial) add_total(k5[i], partial), add_total(k5[j], partial);
}

#if !defined(__CUDACC__)
constexpr int words_for(i64 bits, int tile_bits) {
  return (bits + tile_bits - 1) / tile_bits * (tile_bits / 64);
}

// Symmetric bit matrix over one vertex list.
struct BitTile {
  int row_words = 0;
  std::vector<u64> bits;

  void reset(int size, int tile_bits) {
    row_words = words_for(size, tile_bits);
    bits.assign(i64{size} * row_words, 0);
  }
  void connect(int i, int j) {
    bits[i64{i} * row_words + j / 64] |= u64{1} << (j % 64);
    bits[i64{j} * row_words + i / 64] |= u64{1} << (i % 64);
  }
  void narrow(std::vector<u32>& words) const {
    words.resize(bits.size() * 2);
    for (std::size_t w = 0; w < words.size(); ++w) words[w] = static_cast<u32>(bits[w / 2] >> (w % 2 * 32));
  }
};

template <class Ops, class Word>
ORCA5_HD inline void tile_all_edges(const Word* bits, int rows, int row_words, i32 row_limit, i64* k4, i64* k5) {
  constexpr int kBits = 8 * sizeof(Word);
  for (int i = 0; i < rows; ++i)
    for (int j = i + 1; j < rows; ++j)
      if (bits[i64{i} * row_words + j / kBits] >> (j % kBits) & 1)
        tile_edge<Ops>(bits, row_words, row_limit, i, j, k4, k5);
}

// Same totals as tile_all_edges, with 64-bit partials, for the CPU engine. `both` is scratch of
// `words` words. Rows of W = 1, 2 or 3 words get an instance that works in registers.
template <class Ops, int W = 0>
ORCA5_HD inline void tile_cliques(const u64* bits, int rows, int words, u64* both, i64* k4, i64* k5) {
  if constexpr (W == 0) {
    if (words == 1) return tile_cliques<Ops, 1>(bits, rows, 1, both, k4, k5);
    if (words == 2) return tile_cliques<Ops, 2>(bits, rows, 2, both, k4, k5);
    if (words == 3) return tile_cliques<Ops, 3>(bits, rows, 3, both, k4, k5);
  } else {
    words = W;
  }
  u64 held[W + 1];
  if constexpr (W != 0) both = held;
  for (int i = 0; i < rows; ++i) {
    const u64* a = bits + i64{i} * words;
    for (int v = i / 64; v < words; ++v) {
      u64 ends = a[v];
      if (v == i / 64) ends &= ~u64{0} << (i % 64);
      for (; ends; ends &= ends - 1) {
        const int j = v * 64 + lowest_bit(ends);
        const u64* b = bits + i64{j} * words;
        i64 shared = 0;
        for (int w = 0; w < words; ++w) {
          both[w] = a[w] & b[w];
          shared += popcount_word(both[w]);
        }
        if (shared == 0) continue;
        k4[i] += shared, k4[j] += shared;
        if (shared < 2) continue;
        i64 sum = 0;
        for (int w = v; w < words; ++w) {
          u64 rest = both[w];
          if (w == v) rest &= ~u64{0} << (j % 64);
          for (; rest; rest &= rest - 1) {
            const int k = w * 64 + lowest_bit(rest);
            const u64* c = bits + i64{k} * words;
            i64 seen = 0;
            if constexpr (W == 0) {
              seen = Ops::and2(both, c, words);
            } else {
              for (int u = 0; u < W; ++u) seen += popcount_word(both[u] & c[u]);
            }
            k5[k] += seen, sum += seen;
          }
        }
        k5[i] += sum, k5[j] += sum;
      }
    }
  }
}
#endif

}  // namespace orca5
