// Standalone program for sanitizer builds. Inputs are heap blocks of their exact size, so a load
// past a tail is caught. Exits 0 when all instruction sets, thread counts and tile kernels agree.

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <random>
#include <vector>

#include "orca5_intersect.hpp"
#include "orca5_simd_engine.hpp"

using namespace orca5;

namespace {

int failures = 0;

void expect(bool good, const char* what, int size, int isa) {
  if (good) return;
  ++failures;
  std::fprintf(stderr, "mismatch: %s, size %d, isa %d\n", what, size, isa);
}

int split_after_one_row(const u32* bits, i32 rows, i32 words, i32, i64* k4, i64* k5) {
  return orca5_tile_counts_u32(bits, rows, words, 1, k4, k5);
}

// linked(u, v), u < v, tells whether an edge exists.
template <class Linked>
void check_graph(const char* what, i32 n, Linked linked) {
  std::vector<std::vector<i32>> rows(n);
  for (i32 u = 0; u < n; ++u)
    for (i32 v = u + 1; v < n; ++v)
      if (linked(u, v)) rows[u].push_back(v), rows[v].push_back(u);
  std::vector<i64> indptr{0};
  std::vector<i32> indices;
  for (const auto& row : rows) {
    for (const i32 v : row) indices.push_back(v);
    indptr.push_back(indices.size());
  }
  indptr.shrink_to_fit(), indices.shrink_to_fit();
  const auto count = [&](int isa, int threads, int gallop, int bits, int grain, TileCounts* tiles) {
    const i32 n = static_cast<i32>(indptr.size()) - 1;  // with any padding
    std::vector<i64> out(i64{n} * 73);
    int used = 0;
    const int status = orca5_engine_count(n, indptr.data(), indices.data(), isa, threads, gallop, bits, grain, tiles,
                                          out.data(), &used);
    expect(status == 0 && used == isa, what, n, isa);
    return out;
  };
  const bool wide = n > 512;  // costly, so one run per instruction set
  auto expected = count(kScalar, wide ? 8 : 1, 16, 256, 16, nullptr);
  for (int isa = kScalar; isa <= kNeon; ++isa) {
    if (!(orca5_supported_isas() >> isa & 1) || (wide && isa == kScalar)) continue;
    expect(count(isa, wide ? 8 : 4, 1, 64, 1, nullptr) == expected, what, n, isa);
    if (wide) continue;
    expect(count(isa, 1, 16, 256, 3, split_after_one_row) == expected, what, n, isa);
    expect(count(isa, 2, 1024, 128, 4096, orca5_tile_counts_u32) == expected, what, n, isa);
  }
  if (wide) return;
  std::vector<i32> edges;  // each in both directions, and a self-loop at every vertex
  for (i32 u = 0; u < n; ++u) {
    edges.insert(edges.end(), {u, u});
    for (const i32 v : rows[u]) edges.insert(edges.end(), {u, v});
  }
  edges.shrink_to_fit();
  std::vector<i64> out(i64{n} * 73);
  int used = 0;
  const int status = orca5_count_orbits_edges(n, edges.size() / 2, edges.data(), kAuto, 3, out.data(), &used);
  expect(status == 0 && out == expected, "edges", n, used);
  // Isolated vertices change no count, but above 65536 vertices the engine takes other paths.
  constexpr i32 kPadded = 70000;
  indptr.resize(kPadded + 1, i64{indptr.back()});
  indptr.shrink_to_fit();
  expected.resize(i64{kPadded} * 73, 0);
  for (int isa = kScalar; isa <= kNeon; ++isa)
    if (orca5_supported_isas() >> isa & 1)
      expect(count(isa, 2, 16, 256, 16, nullptr) == expected, what, kPadded, isa);
}

template <class K>
void check_lists(int isa) {
  std::mt19937 random(5);
  const auto draw = [&random](std::size_t size, unsigned step) {
    std::vector<i32> list;
    list.reserve(size);
    for (i32 x = 0; list.size() < size; ++x)
      if (random() % step == 0) list.push_back(x);
    return list;
  };
  for (int na = 0; na < 40; ++na)
    for (int nb = na; nb < 200; nb += 1 + nb / 5) {
      const auto a = draw(na, 3), b = draw(nb, 2);
      std::vector<i32> common, out;
      std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
      for (const i64 gallop : {1, 1024}) {
        const i64 found = K::common(a, b, gallop, &out);
        expect(out == common && found == K::common(b, a, gallop, nullptr), "intersection", nb, isa);
      }
    }
}

template <class K>
void check_scatter(int isa) {
  std::mt19937_64 random(3);
  for (int round = 0; round < 64; ++round) {
    const u64 lanes = random() & (random() >> round);
    alignas(32) u32 narrow[64] = {};
    alignas(32) i64 wide[64] = {};
    K::scatter_add_u32(narrow, lanes, 7);
    K::scatter_add_i64(wide, lanes, -7);
    for (int l = 0; l < 64; ++l) {
      const int hit = lanes >> l & 1;
      expect(narrow[l] == 7u * hit && wide[l] == -7 * hit, "scatter", l, isa);
    }
  }
}

}  // namespace

int main() {
  check_scatter<ScalarKernels>(kScalar);
  check_lists<ScalarKernels>(kScalar);
#if defined(__x86_64__)
  if (orca5_supported_isas() >> kAvx2 & 1) check_lists<Avx2Kernels>(kAvx2), check_scatter<Avx2Kernels>(kAvx2);
#elif defined(__aarch64__)
  check_lists<NeonKernels>(kNeon);
#endif
  for (const int n : {0, 1, 9}) check_graph("isolated", n, [](i32, i32) { return false; });
  check_graph("star", 300, [](i32 u, i32) { return u == 0; });
  for (const int n : {2, 5, 33, 66}) check_graph("clique", n, [](i32, i32) { return true; });
  // Vertex 0 has over 64 neighbours and few triangles, all in a clique, so it does without bit rows.
  check_graph("hub", 400, [](i32 u, i32 v) {
    if (v < 12) return true;
    if (u == 0) return v % 2 != 0;
    return (u + v) % 2 != 0 && u * v % 5 < 2;
  });
  // Every degree is above 256, so some later neighbourhood needs several tiles.
  check_graph("wide", 516, [](i32 u, i32 v) { return (v - u) % 2 != 0 || v < 8; });
  std::mt19937 random(11);
  for (const unsigned percent : {4, 20, 55, 90})
    check_graph("random", 50 + percent / 2, [&](i32, i32) { return random() % 100 < percent; });
  std::printf("isas %d failures %d\n", orca5_supported_isas(), failures);
  return failures != 0;
}
