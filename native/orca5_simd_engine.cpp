// Bit-parallel 73-orbit engine: the solve, the passes in order, the choice of kernels and the C ABI.
//
// For a root a and its neighbour b, let q(c) = |N(a) & N(b) & N(c)|, c in N(b). Every raw sum of
// orca5_equations.hpp is one over wedges a-b-c and triangles abc of products of degrees, codegrees
// and q. Terms of (b, c) alone are summed once per b (Base), and those of a triangle in the edge bc
// alone in one pass (Opposite). The sum of q(c) * tri(b, c) over wedges is F - T - S, by exchanging
// the hubs of diamonds: F sums far_tri both ways of bd over triangles abd, T sums q * tri(b, d) over
// ordered pairs, S sums tri(a, b)^2. A 5-cycle is an edge between two vertices at distance 2, scanned
// from the end that fewer roots reach, for eight roots at once (Lane).
#include "orca5_simd_engine.hpp"

#include <span>
#include <system_error>

#include "orca5_v4_roots.hpp"

namespace orca5 {
namespace {

// Combines the root sums of v with what other roots added to it, then solves.
int Engine::finish(i32 v) const {
  i64* A = raw(v);
  const Shared& s = total[v];
  if (A[2] != 3 * s[kK4]) return kK4Disagreement;
  i64 near_k4 = 0, near_pairs = 0;
  for (i64 p = ptr[v]; p < ptr[v + 1]; ++p) {
    const Side& other = side[adj[p]];
    near_k4 += other.fours, near_pairs += other.pairs;
  }
  // Edges opposite in each triangle at v, and F of the sum of q * t. 45 and 54 are halved already.
  const Opposite& opposite = around[v];
  A[15] += 2 * opposite.deg; A[29] -= 2 * opposite.deg;
  A[27] += 2 * opposite.tri; A[43] -= opposite.tri; A[45] -= opposite.tri;
  A[51] -= opposite.tri; A[59] += opposite.tri;
  A[39] -= 2 * opposite.squares + opposite.tri; A[54] += opposite.squares;

  A[14] = s[kK4]; A[72] = s[kK5]; A[17] = s[k17]; A[20] = s[k20];
  A[49] = s[k49] / 2; A[64] = s[k64] / 2; A[69] = s[k69] / 2;
  A[52] = s[k52] - 2 * A[64] - A[0];
  A[35] = near_pairs - s[k35] - A[52];
  A[56] = 3 * near_k4 - 2 * s[kEdge] + 3 * s[kFace];
  A[65] = s[kEdge] - 3 * s[kK4] - 3 * s[kFace];
  A[70] = s[kFace] - s[kK4];
  A[62] = (s[k62] - A[68] - 2 * A[71] - A[13]) / 2 + 3 * s[kFace];
  return solve_orbits(A, deg[v]);
}

// Indexed by Isa. Only K::apart and the kernels carry target attributes.
#if defined(__x86_64__)
#if defined(__SANITIZE_ADDRESS__) && !defined(__AVX512VPOPCNTDQ__)
constexpr Visit kAvx512Visit = nullptr;  // this build host could not run it
#else
constexpr Visit kAvx512Visit = visit<Avx512Kernels>;
#endif
constexpr Visit kVisits[] = {nullptr, visit<ScalarKernels>, visit<Avx2Kernels>, kAvx512Visit, nullptr};
#elif defined(__aarch64__)
constexpr Visit kVisits[] = {nullptr, visit<ScalarKernels>, nullptr, nullptr, visit<NeonKernels>};
#else
constexpr Visit kVisits[] = {nullptr, visit<ScalarKernels>, nullptr, nullptr, nullptr};
#endif

int Engine::count(const i64* indptr, const i32* indices, Visit visit, int threads, int grain) {
  i64 work = n;  // the sum of cost: a vertex of degree d adds d to each of d neighbours
  for (i64 v = 0; v < n; ++v) {
    const i64 d = indptr[v + 1] - indptr[v];
    widest = std::max(widest, d);
    work += d * d;
  }
  small_counts = widest < 65535;
  // The result does not depend on this, nor on the two choices below.
  threads = static_cast<int>(std::clamp<i64>(threads, 1, 1 + work / kWorkPerThread));
  parallel = threads > 1;
  // Tables with an entry per vertex pay while they stay in the caches of a core.
  direct_word = n <= kMaxDirect;
  batch_r34 = small_counts && n * kLaneBytes <= 2 * kPrivateCache && work >= threads * kWorkPerBatch;
  WorkerPool pool(threads);
  relabel(pool, indptr, indices);
  for (i64 v = 0; v < n; ++v)
    if (deg[v] == 1) cost[v] = 1;  // no pass does more than constant work there
  pool.plan(std::span<const i64>(cost.data(), n), grain);
  cost.release();

  const i64 size = ptr[n];
  tri.allocate(size), arcs.allocate(size + kAhead);
  std::fill_n(arcs.data() + size, kAhead, Arc{0, 0});
  far_deg.allocate(size), far_tri.allocate(size);
  around.allocate(n);
  sums.allocate(n), side.allocate(n), base.allocate(n), total.allocate(n);
  std::vector<std::unique_ptr<Worker>> workers(threads);
  pool.each([&](int w) {
    try {
      workers[w] = std::make_unique<Worker>(n, widest);
    } catch (const std::bad_alloc&) {
      return;
    }
    tri.clear_part(size, w, threads);
    far_deg.clear_part(size, w, threads);
    far_tri.clear_part(size, w, threads);
    around.clear_part(n, w, threads);
    total.clear_part(n, w, threads);
  });
  for (const auto& s : workers)
    if (!s) return kNoMemory;

  const auto step = [&](Pass pass, int w, const i32* first, const i32* last, i64 lo, i64 hi) {
    Worker& s = *workers[w];
    if (s.status) return;
    try {
      visit({*this, s, pass, first, last, lo, hi});
    } catch (const std::bad_alloc&) {
      s.status = kNoMemory;
    }
  };
  for (const Pass pass : {Pass::kTriangles, Pass::kMirror, Pass::kLinks, Pass::kBases, Pass::kOpposites,
                          Pass::kRoots, Pass::kSolve}) {
    if (pass == Pass::kMirror || pass == Pass::kBases || pass == Pass::kSolve) {
      const i64 weight = pass == Pass::kSolve ? 64 : 4;  // of a vertex, in arcs
      pool.range(n, [this, weight](i64 v) { return ptr[v] + weight * v; },
                 [&](int w, i64 lo, i64 hi) { step(pass, w, nullptr, nullptr, lo, hi); });
    } else {
      pool.run([&](int w, const i32* first, const i32* last) { step(pass, w, first, last, 0, 0); },
               [&](int w) {
                 if (pass == Pass::kOpposites && !direct_word) workers[w]->drop_counters();
                 if (pass == Pass::kRoots) step(Pass::kCycles, w, nullptr, nullptr, 0, 0);
               });
    }
    for (const auto& s : workers)
      if (s->status) return s->status;
    if (pass == Pass::kMirror) orient(pool);
    if (pass == Pass::kLinks) tri.release();
    if (pass == Pass::kBases) sums.release();
    if (pass == Pass::kOpposites) dag_ptr.release(), dag_adj.release();
  }
  pool.each([&](int w) { workers[w].reset(); });
  return 0;
}

}  // namespace

extern "C" {

int orca5_compiled_isas(void) {
  int mask = 0;
  for (int isa = kScalar; isa <= kNeon; ++isa) mask |= (kVisits[isa] != nullptr) << isa;
  return mask;
}

int orca5_supported_isas(void) {
#if defined(__x86_64__)
  if (!__builtin_cpu_supports("popcnt") || !__builtin_cpu_supports("avx2")) return 1 << kScalar;
  if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512vpopcntdq"))
    return 1 << kScalar | 1 << kAvx2;
#endif
  return orca5_compiled_isas();
}

i32 orca5_partial_row_limit(i64 row_bits) { return partial_row_limit(row_bits); }

int orca5_tile_counts_u32(const u32* bits, i32 rows, i32 row_words, i32 row_limit, i64* k4, i64* k5) {
  if (row_limit < 1 || row_limit > partial_row_limit(i64{row_words} * 32)) return 1;
  tile_all_edges<PortableWords>(bits, rows, row_words, row_limit, k4, k5);
  return 0;
}

int orca5_engine_count(i64 n, const i64* indptr, const i32* indices, int isa, int threads, int gallop_ratio,
                       int tile_bits, int lpt_grain, TileCounts* tiles, i64* out, int* isa_used) {
  const int supported = orca5_supported_isas();
  if (isa == kAuto)
    for (isa = kNeon; !(supported >> isa & 1);) --isa;
  if (!(supported >> isa & 1)) return kIsaUnsupported;
  for (i64 v = 0; v < n; ++v)
    if (indptr[v + 1] - indptr[v] > kMaxDegree) return kDegreeLimit;
  *isa_used = isa;
  try {
    Engine engine({n, out, gallop_ratio, tile_bits, tiles});
    return engine.count(indptr, indices, kVisits[isa], threads, lpt_grain);
  } catch (const std::bad_alloc&) {
    return kNoMemory;
  } catch (const std::system_error&) {
    return kNoThreads;
  }
}

int orca5_count_orbits_csr(i64 n, const i64* indptr, const i32* indices, int isa, int threads, i64* out,
                           int* isa_used) {
  if (n < 0 || n > INT32_MAX || threads < 1 || threads > kMaxThreads) return kInvalidInput;
  if (isa < kAuto || isa > kNeon) return kIsaUnsupported;
  std::fill_n(out, n * kOrbits, i64{0});
  return orca5_engine_count(n, indptr, indices, isa, threads, 16, 256, 16, nullptr, out, isa_used);
}

int orca5_count_orbits_edges(i64 n, i64 m, const i32* edges, int isa, int threads, i64* out, int* isa_used) {
  if (n < 0 || n > INT32_MAX || m < 0) return kInvalidInput;
  try {
    std::vector<std::array<i32, 2>> arcs;
    for (i64 e = 0; e < m; ++e) {
      const i32 u = edges[2 * e], v = edges[2 * e + 1];
      if (u < 0 || v < 0 || u >= n || v >= n) return kInvalidInput;
      if (u != v) arcs.push_back({u, v}), arcs.push_back({v, u});
    }
    std::sort(arcs.begin(), arcs.end());
    arcs.erase(std::unique(arcs.begin(), arcs.end()), arcs.end());
    std::vector<i64> indptr(n + 1);
    std::vector<i32> indices;
    for (const auto& [u, v] : arcs) ++indptr[u + 1], indices.push_back(v);
    for (i64 v = 0; v < n; ++v) indptr[v + 1] += indptr[v];
    return orca5_count_orbits_csr(n, indptr.data(), indices.data(), isa, threads, out, isa_used);
  } catch (const std::bad_alloc&) {
    return kNoMemory;
  }
}
}
}  // namespace orca5
