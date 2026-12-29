// Vector kernels per instruction set, and sorted int32 set intersection built on them. x86
// variants carry target attributes, so the library loads on any x86-64 CPU. match(a, b) is a
// bit mask of the lanes of a that occur in block b.
//
// apart(body) compiles body as one function for the instruction set. Narrow names the kernels that
// do as well on lists and on rows of one or two words, so that such code is compiled only once.
//
// r34_accum8 adds up rows of eight 16-bit counts into 32-bit lanes, which the caller must know not
// to overflow. r34_weigh8 adds own[l] * sums[l] to totals[l / 2 + l % 2 * 4].
//
// scatter_add_u32 and _i64 add a value to sums[l] for each bit l of a word. They may rewrite all 64
// sums, which must be aligned to 32 bytes. The first pays from kScatterBits set bits on.
#pragma once

#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "orca5_bitset_tile.hpp"

#if defined(__x86_64__)
#include <immintrin.h>
#define ORCA5_AVX2 __attribute__((target("avx2,popcnt")))
#define ORCA5_AVX512 __attribute__((target("avx2,avx512f,avx512vpopcntdq,popcnt")))
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#define ORCA5_INLINE inline __attribute__((always_inline))
#define ORCA5_ABSORB __attribute__((always_inline))  // for lambdas

namespace orca5 {

using List = std::span<const i32>;  // strictly increasing

// Number of common elements, which also replace those of `out` unless it is null.
// Gallops once the longer list is at least `gallop_ratio` times the shorter one.
template <class K>
ORCA5_INLINE i64 intersect(List left, List right, i64 gallop_ratio, std::vector<i32>* out) {
  constexpr int kWidth = K::width;
  if (left.size() > right.size()) std::swap(left, right);
  const i32 *a = left.data(), *b = right.data();
  const i64 na = left.size(), nb = right.size();
  if (out) out->resize(na);
  if (na == 0) return 0;
  i32* const common = out ? out->data() : nullptr;
  i64 i = 0, j = 0, found = 0;
  if (nb / na >= gallop_ratio) {
    for (; i < na; ++i) {
      const i32 x = a[i];
      i64 step = kWidth;
      const auto skip = [&] {  // over `step` values, if all are below x
        const bool below = j + step <= nb && b[j + step - 1] < x;
        if (below) j += step;
        return below;
      };
      while (skip()) step *= 2;
      while (step > kWidth) step /= 2, skip();
      if (j + kWidth > nb) break;  // the merge finishes the tail
      if (!K::contains(b + j, x)) continue;
      if (common) common[found] = x;
      ++found;
    }
  } else {
    while (i + kWidth <= na && j + kWidth <= nb) {
      const i32 last_a = a[i + kWidth - 1], last_b = b[j + kWidth - 1];
      unsigned hit = K::match(a + i, b + j);
      if (common) {
        for (; hit; hit &= hit - 1) common[found++] = a[i + lowest_bit(hit)];
      } else {
        found += popcount_word(hit);
      }
      i += last_a <= last_b ? kWidth : 0;
      j += last_b <= last_a ? kWidth : 0;
    }
  }
  while (i < na && j < nb) {
    const i32 x = a[i], y = b[j];
    if (x == y) {
      if (common) common[found] = x;
      ++found;
    }
    i += x <= y;
    j += y <= x;
  }
  if (out) out->resize(found);
  return found;
}

// Popcount of x & y, for rows of kWords words if that is 1 or 2, else of `words` words.
template <class K, int kWords>
ORCA5_INLINE i64 overlap(const u64* x, const u64* y, int words) {
  if constexpr (kWords == 1) {
    return popcount_word(x[0] & y[0]);
  } else if constexpr (kWords == 2) {
    return popcount_word(x[0] & y[0]) + popcount_word(x[1] & y[1]);
  } else {
    return K::and2(x, y, words);
  }
}

template <class Sum, class Count>
ORCA5_INLINE Sum sum_listed(const Count* counts, const i32* x, i64 left) {
  Sum sum = 0;
  for (; left >= 8; left -= 8, x += 8) {
    sum += Sum{counts[x[0]]} + counts[x[1]] + counts[x[2]] + counts[x[3]];
    sum += Sum{counts[x[4]]} + counts[x[5]] + counts[x[6]] + counts[x[7]];
  }
  for (; left > 0; --left, ++x) sum += counts[*x];
  return sum;
}

struct PortableLanes {
  static constexpr int kScatterBits = 65;  // never
  template <class Body>
  __attribute__((noinline)) static void apart(const Body& body) {
    body();
  }
  ORCA5_INLINE static void scatter_add_u32(u32* sums, u64 lanes, u32 value) {
    for (; lanes; lanes &= lanes - 1) sums[lowest_bit(lanes)] += value;
  }
  ORCA5_INLINE static void scatter_add_i64(i64* sums, u64 lanes, i64 value) {
    for (; lanes; lanes &= lanes - 1) sums[lowest_bit(lanes)] += value;
  }
  ORCA5_INLINE static void r34_accum8(const u16* rows, const i32* edges, i64 count, bool /*prefetch*/, u32* sums) {
    u32 sum[8] = {};
    for (i64 p = 0; p < count; ++p) {
      const u16* const row = rows + i64{edges[p]} * 8;
      for (int l = 0; l < 8; ++l) sum[l] += row[l];
    }
    for (int l = 0; l < 8; ++l) sums[l] = sum[l];
  }
  ORCA5_INLINE static void r34_weigh8(const u16* own, const u32* sums, u64* totals) {
    for (int l = 0; l < 8; ++l) totals[l / 2 + l % 2 * 4] += u64{own[l]} * sums[l];
  }
};

// The faster way for `lanes` with `count` bits set.
template <class K>
ORCA5_INLINE void scatter_add(u32* sums, u64 lanes, i64 count, u32 value) {
  if (count >= K::kScatterBits) return K::scatter_add_u32(sums, lanes, value);
  PortableLanes::scatter_add_u32(sums, lanes, value);
}

struct ScalarKernels : PortableWords, PortableLanes {
  using Narrow = ScalarKernels;
  static constexpr int width = 1;
  static unsigned match(const i32* a, const i32* b) { return *a == *b; }
  static bool contains(const i32* b, i32 x) { return *b == x; }
  static i64 common(List a, List b, i64 ratio, std::vector<i32>* out) {
    return intersect<ScalarKernels>(a, b, ratio, out);
  }
};

#if defined(__x86_64__)
struct Avx2Kernels {
  static constexpr int width = 8;
  static constexpr int kVectorWords = 8;  // below this many words, hardware popcnt is faster
  static constexpr int kScatterBits = 6;
  using Narrow = Avx2Kernels;
  template <class Body>
  ORCA5_AVX2 __attribute__((noinline)) static void apart(const Body& body) {
    body();
  }
  ORCA5_AVX2 static i64 common(List a, List b, i64 ratio, std::vector<i32>* out) {
    return intersect<Avx2Kernels>(a, b, ratio, out);
  }
  ORCA5_AVX2 static __m256i load(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
  ORCA5_AVX2 static unsigned match(const i32* a, const i32* b) {
    const __m256i left = load(a), turn = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
    __m256i right = load(b), hit = _mm256_cmpeq_epi32(left, right);
    for (int r = 1; r < width; ++r) {
      right = _mm256_permutevar8x32_epi32(right, turn);
      hit = _mm256_or_si256(hit, _mm256_cmpeq_epi32(left, right));
    }
    return _mm256_movemask_ps(_mm256_castsi256_ps(hit));
  }
  ORCA5_AVX2 static bool contains(const i32* b, i32 x) {
    return _mm256_movemask_epi8(_mm256_cmpeq_epi32(load(b), _mm256_set1_epi32(x))) != 0;
  }
  // Popcount of each 64-bit lane, by nibble lookup.
  ORCA5_AVX2 static __m256i lane_counts(__m256i v) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m256i low = _mm256_set1_epi8(15);
    const __m256i high = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
    const __m256i bytes = _mm256_add_epi8(_mm256_shuffle_epi8(table, _mm256_and_si256(v, low)),
                                          _mm256_shuffle_epi8(table, high));
    return _mm256_sad_epu8(bytes, _mm256_setzero_si256());
  }
  ORCA5_AVX2 static i64 lane_sum(__m256i sum) {
    const __m128i half = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    return _mm_cvtsi128_si64(half) + _mm_extract_epi64(half, 1);
  }
  ORCA5_AVX2 static i32 and2(const u64* a, const u64* b, int words) { return and3(a, b, b, words); }
  ORCA5_AVX2 static i32 and3(const u64* a, const u64* b, const u64* c, int words) {
    if (words < kVectorWords) return PortableWords::and3(a, b, c, words);
    __m256i sum = _mm256_setzero_si256();
    int w = 0;
    for (; w + 4 <= words; w += 4) {
      const __m256i v = _mm256_and_si256(_mm256_and_si256(load(a + w), load(b + w)), load(c + w));
      sum = _mm256_add_epi64(sum, lane_counts(v));
    }
    return lane_sum(sum) + PortableWords::and3(a + w, b + w, c + w, words - w);
  }
  // Eight sums at a time, but for a half without set bits.
  ORCA5_AVX2 static void scatter_add_u32(u32* sums, u64 lanes, u32 value) {
    const __m256i bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i add = _mm256_set1_epi32(static_cast<int>(value));
    for (int half = 0; half < 2; ++half, lanes >>= 32, sums += 32) {
      const u32 low = static_cast<u32>(lanes);
      if (low == 0) continue;
      __m256i rest = _mm256_set1_epi32(static_cast<int>(low));
      for (int l = 0; l < 32; l += 8) {
        const __m256i hit = _mm256_cmpeq_epi32(_mm256_and_si256(rest, bits), bits);
        __m256i* const at = reinterpret_cast<__m256i*>(sums + l);
        _mm256_store_si256(at, _mm256_add_epi32(_mm256_load_si256(at), _mm256_and_si256(add, hit)));
        rest = _mm256_srli_epi32(rest, 8);
      }
    }
  }
  ORCA5_AVX2 static void scatter_add_i64(i64* sums, u64 lanes, i64 value) {
    const __m256i bits = _mm256_setr_epi64x(1, 2, 4, 8), add = _mm256_set1_epi64x(value);
    for (; lanes; lanes >>= 4, sums += 4) {
      const __m256i hit = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(lanes), bits), bits);
      __m256i* const at = reinterpret_cast<__m256i*>(sums);
      _mm256_store_si256(at, _mm256_add_epi64(_mm256_load_si256(at), _mm256_and_si256(add, hit)));
    }
  }
  // A row of eight 16-bit counts, which is aligned to its size, as 32-bit lanes.
  ORCA5_AVX2 static __m256i widen_row(const u16* row) {
    return _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row)));
  }
  ORCA5_AVX2 static void r34_accum8(const u16* rows, const i32* edges, i64 count, bool prefetch, u32* sums) {
    __m256i even = _mm256_setzero_si256(), odd = _mm256_setzero_si256();
    i64 p = 0;
    for (; p + 4 <= count; p += 4) {
      if (prefetch && p + 12 <= count)
        for (int ahead = 8; ahead < 12; ++ahead) __builtin_prefetch(rows + i64{edges[p + ahead]} * 8);
      even = _mm256_add_epi32(even, widen_row(rows + i64{edges[p]} * 8));
      odd = _mm256_add_epi32(odd, widen_row(rows + i64{edges[p + 1]} * 8));
      even = _mm256_add_epi32(even, widen_row(rows + i64{edges[p + 2]} * 8));
      odd = _mm256_add_epi32(odd, widen_row(rows + i64{edges[p + 3]} * 8));
    }
    for (; p < count; ++p) even = _mm256_add_epi32(even, widen_row(rows + i64{edges[p]} * 8));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums), _mm256_add_epi32(even, odd));
  }
  ORCA5_AVX2 static void r34_weigh8(const u16* own, const u32* sums, u64* totals) {
    const __m256i k = widen_row(own), sum = load(sums);
    const __m256i even = _mm256_mul_epu32(k, sum);  // lanes 0 2 4 6
    const __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(k, 32), _mm256_srli_epi64(sum, 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(totals), _mm256_add_epi64(load(totals), even));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(totals + 4), _mm256_add_epi64(load(totals + 4), odd));
  }
};

// Eight words at a time; lists, sums and rows of counts as with AVX2.
struct Avx512Kernels : Avx2Kernels {
  template <class Body>
  ORCA5_AVX512 __attribute__((noinline)) static void apart(const Body& body) {
    body();
  }
  // _mm512_reduce_add_epi64 would do, but GCC 12 warns about an undefined value inside it.
  ORCA5_AVX512 static i32 wide_sum(__m512i sum) {
    alignas(64) u64 lanes[8];
    _mm512_store_si512(lanes, sum);
    return std::accumulate(lanes, lanes + 8, u64{0});
  }
  ORCA5_AVX512 static i32 and2(const u64* a, const u64* b, int words) { return and3(a, b, b, words); }
  ORCA5_AVX512 static i32 and3(const u64* a, const u64* b, const u64* c, int words) {
    __m512i sum = _mm512_setzero_si512();
    for (int w = 0; w < words; w += 8) {
      const __mmask8 keep = words - w >= 8 ? 255 : (1 << (words - w)) - 1;
      const __m512i both = _mm512_and_si512(_mm512_maskz_loadu_epi64(keep, a + w),
                                            _mm512_maskz_loadu_epi64(keep, b + w));
      const __m512i all = _mm512_and_si512(both, _mm512_maskz_loadu_epi64(keep, c + w));
      sum = _mm512_add_epi64(sum, _mm512_popcnt_epi64(all));
    }
    return wide_sum(sum);
  }
};
#elif defined(__aarch64__)
struct NeonKernels : PortableLanes {
  using Narrow = NeonKernels;
  static constexpr int width = 4;
  static i64 common(List a, List b, i64 ratio, std::vector<i32>* out) {
    return intersect<NeonKernels>(a, b, ratio, out);
  }
  static unsigned match(const i32* a, const i32* b) {
    const int32x4_t left = vld1q_s32(a);
    int32x4_t right = vld1q_s32(b);
    uint32x4_t hit = vceqq_s32(left, right);
    for (int r = 1; r < width; ++r) {
      right = vextq_s32(right, right, 1);
      hit = vorrq_u32(hit, vceqq_s32(left, right));
    }
    const uint32x4_t weight = {1, 2, 4, 8};
    return vaddvq_u32(vandq_u32(hit, weight));
  }
  static bool contains(const i32* b, i32 x) { return vmaxvq_u32(vceqq_s32(vld1q_s32(b), vdupq_n_s32(x))) != 0; }
  static i32 and2(const u64* a, const u64* b, int words) { return and3(a, b, b, words); }
  static i32 and3(const u64* a, const u64* b, const u64* c, int words) {
    i32 total = 0;
    int w = 0;
    for (; w + 2 <= words; w += 2) {
      const uint64x2_t all = vandq_u64(vandq_u64(vld1q_u64(a + w), vld1q_u64(b + w)), vld1q_u64(c + w));
      total += vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(all)));
    }
    return total + PortableWords::and3(a + w, b + w, c + w, words - w);
  }
  static void r34_accum8(const u16* rows, const i32* edges, i64 count, bool /*prefetch*/, u32* sums) {
    uint32x4_t low = vdupq_n_u32(0), high = vdupq_n_u32(0);
    for (i64 p = 0; p < count; ++p) {
      const uint16x8_t row = vld1q_u16(rows + i64{edges[p]} * 8);
      low = vaddw_u16(low, vget_low_u16(row));
      high = vaddw_u16(high, vget_high_u16(row));
    }
    vst1q_u32(sums, low), vst1q_u32(sums + 4, high);
  }
};
#endif
}  // namespace orca5
