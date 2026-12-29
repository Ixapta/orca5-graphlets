// State of the 73-orbit engine. The method is described in orca5_simd_engine.cpp.
#pragma once

#include "orca5_simd_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "orca5_equations.hpp"
#include "orca5_intersect.hpp"
#include "orca5_scheduler.hpp"

namespace orca5 {
namespace {

constexpr i64 kMaxRowWords = i64{1} << 23;  // 64 MiB of bit rows per worker
constexpr i64 kWorkPerThread = i64{1} << 16;  // wedges that justify one more thread
constexpr i64 kWorkPerBatch = i64{1} << 17;  // wedges per thread that justify its table of counts
constexpr i64 kPrivateCache = i64{1} << 19;  // bytes; the second-level cache of common cores
constexpr std::size_t kHugePage = std::size_t{1} << 21;
constexpr int kLanes = 8;  // roots whose 5-cycles are counted together
constexpr i64 kLaneBytes = kLanes * i64{sizeof(u16)};
constexpr i64 kMaxDirect = kPrivateCache / i64{sizeof(u64)};  // vertices with a word each
constexpr int kAhead = 8;  // arcs between a prefetch and its use; `arcs` is padded by as many

// Totals of vertices x other than the root.
// kEdge: K4 on edge ab, over arcs with x in N(a)&N(b). kFace: q over triangles in N(x).
enum Slot { k17, k20, k35, k49, k52, k62, k64, k69, kEdge, kFace, kRootSlots, kK4 = kRootSlots, kK5, kSlots };
using Shared = std::array<i64, kSlots>;

// Uninitialised, so that pages go to the thread that first writes them.
template <class T>
class Buffer {
  static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);

 public:
  Buffer() = default;
  explicit Buffer(i64 size) { allocate(size); }
  void allocate(i64 size) {
    const std::size_t bytes = std::max<std::size_t>(size * sizeof(T), 1);
    const bool large = bytes >= kHugePage;
    void* block = nullptr;
    if (posix_memalign(&block, large ? kHugePage : 64, bytes) != 0) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (large) madvise(block, bytes, MADV_HUGEPAGE);  // only a hint, so failure is harmless
#endif
    data_.reset(static_cast<T*>(block));
  }
  void release() { data_.reset(); }
  T* data() const { return data_.get(); }
  T& operator[](i64 i) const { return data_.get()[i]; }
  void clear_part(i64 size, int w, int parts) const {
    std::fill(data() + size * w / parts, data() + size * (w + 1) / parts, T{});
  }

 private:
  struct Free {
    void operator()(T* block) const { std::free(block); }
  };
  std::unique_ptr<T[], Free> data_;
};

// Loses its contents when it grows.
template <class T>
class Scratch {
 public:
  T* need(i64 size) {
    if (size > capacity_) {
      const i64 grown = std::max(size, 2 * capacity_);
      data_.allocate(grown);
      capacity_ = grown;
    }
    return data_.data();
  }

 private:
  Buffer<T> data_;
  i64 capacity_ = 0;
};

// Always of one size. Every user restores the zeros.
template <class T>
class Zeroed {
 public:
  T* need(i64 size) {
    if (!data_.data()) {
      data_.allocate(size);
      std::fill_n(data_.data(), size, T{});
    }
    return data_.data();
  }

 private:
  Buffer<T> data_;
};

// What an edge gives to the opposite vertex of each triangle.
struct Opposite {
  i64 deg, tri, squares;
  ORCA5_INLINE void add(const Opposite& other) {
    deg += other.deg, tri += other.tri, squares += other.squares;
  }
};

// For a neighbour b: the sums of q over triangles abc, and of k - 1 over wedges.
struct EdgeSum {
  i64 faces, tail;
};

// Sums in 32 bits, moved to `whole` before the admitted values could overflow.
struct Tally {
  u32* part;
  i64* whole;
  i64 size;
  u64 room;
  ORCA5_INLINE u32 admit(u64 value) {
    const u64 taken = value < UINT32_MAX ? value : UINT32_MAX;
    if (taken > room) spill();
    room -= taken;
    return static_cast<u32>(taken);
  }
  ORCA5_INLINE void spill() {
    for (i64 i = 0; i < size; ++i) whole[i] += part[i], part[i] = 0;
    room = UINT32_MAX;
  }
};

// Puts the codegrees of one root in the batch of its worker.
struct Lane {
  u16* counts;  // kLanes per vertex, one for each root of the batch
  i32* listed;  // the vertices whose counts are not all 0
  i64 size;  // of the list
  int lane;
  bool used;
  ORCA5_INLINE void put(i32 c, i64 k) {
    u16* const own = counts + i64{c} * kLanes;
    u64 old[2];
    static_assert(sizeof old == kLanes * sizeof(u16));
    std::memcpy(old, own, sizeof old);
    listed[size] = c;
    size += (old[0] | old[1]) == 0;
    own[lane] = static_cast<u16>(k);
    used = true;
  }
};

struct alignas(64) Worker {
  // Per vertex, zero between uses. codeg: common neighbours with the root, kept only at
  // distance 2 once the root is set up. spread: q, or list position plus 1.
  std::tuple<std::vector<u16>, std::vector<u32>> codegs;
  std::vector<i32> spread;
  // For word_root: codeg as a bit mask, the sum of q over b, and where that is not 0.
  Zeroed<u64> mask;
  Zeroed<u16> word_q;
  Buffer<i32> q_list;
  alignas(64) u64 near_mask[64];  // mask of each neighbour of the root
  // Reached vertices: neighbours in row order, the root, distance 2. slot inverts reach.
  Buffer<i32> slot, reach;
  Scratch<i64> outer_q;  // per slot at distance 2: the sum of q over b
  Buffer<i64> hub;  // kRootSlots columns, one entry per neighbour of the root
  Scratch<u32> tallies;  // the 32-bit parts of two columns of hub, in whole words of lanes
  Buffer<EdgeSum> edge;  // per neighbour of the root
  Buffer<u32> hits, wide;  // offsets in N(b): triangles, and wedges with codegree above 1
  Scratch<u64> rows;
  std::vector<i32> common, face;
  std::vector<u32> narrow;
  std::vector<u64> both;
  std::vector<i64> sum_a, sum_b;  // per later neighbour
  std::vector<Opposite> own, opposite;  // per later neighbour
  BitTile tile;
  // Roots whose 5-cycles are to be counted.
  Zeroed<u16> counts;
  Buffer<i32> listed;
  i64 n_listed = 0;
  i32 batch[kLanes] = {};
  int batched = 0;
  int status = 0;

  Worker(i64 n, i64 widest)
      : slot(n), reach(n + 1), hub(kRootSlots * widest), edge(widest), hits(widest + 1), wide(widest + 1) {}

  template <class C>
  C* codeg(i64 n) {
    std::vector<C>& all = std::get<std::vector<C>>(codegs);
    if (all.empty()) all.resize(n);
    return all.data();
  }
  i32* counters(i64 n) {
    if (spread.empty()) spread.resize(n);
    return spread.data();
  }
  void drop_counters() { std::vector<i32>().swap(spread); }
  Lane open_lane(i64 n) {
    if (!listed.data()) listed.allocate(n + 1);
    return Lane{counts.need(n * kLanes), listed.data(), n_listed, batched, false};
  }
  void close_lane(const Lane& lane, i32 a) {
    n_listed = lane.size;
    if (lane.used) batch[batched++] = a;
  }
};

enum class Pass { kTriangles, kMirror, kLinks, kBases, kOpposites, kRoots, kCycles, kSolve };
// Where root_in finds q: counters, or bit rows of 1, 2 or more words.
enum class Mode : int { kSpread, kWord, kWord2, kRows };

struct Engine;
// A pass over the vertices listed in first .. last, or over lo .. hi.
struct Job {
  Engine& e;
  Worker& s;
  Pass pass;
  const i32 *first, *last;
  i64 lo, hi;
};
using Visit = void (*)(const Job&);

struct Arc {
  i32 to, tri;
};

// Over the neighbours u of a vertex v, sums of d(u)-1 and tri(v, u).
struct Sums {
  i64 deg, tri;
};

struct Side {
  i64 fours, pairs;
};

// Sums over all c in N(b) of terms of the arc p = (b, c), and a copy of the Sums of b.
struct Base {
  i64 reach_deg;  // sums[c].deg - far_deg[p]
  i64 reach_tri;  // sums[c].tri - far_tri[p]
  i64 deg_deg;  // d(c) * (d(c) - 2)
  i64 tri_deg;  // tri(p) * (d(c) - 2)
  i64 tri_tri;  // tri(p) * (tri(p) - 1)
  i64 far;  // far_tri[p]
  i64 sum_deg, sum_tri;
};

// Over the wedges a-b-c of one b, c not in N[a]. k: codegree of a and c; t: tri(b, c).
struct Moments {
  i64 k_sum, k_k, k_t, q_sum, q_q, q_k;
  ORCA5_INLINE void add_k(i64 k, i64 t) { k_sum += k, k_k += k * k, k_t += k * t; }
  ORCA5_INLINE void add_q(i64 q, i64 k) { q_sum += q, q_q += q * q, q_k += q * k; }
};

// Totals over the vertices at distance 2 from a root.
struct Outer {
  i64 deg;  // codeg^2 * degree
  i64 cycles;  // over edges among them, the product of the codegrees; 0 if left to the batch
};

struct Settings {
  i64 n;
  i64* out;
  int gallop_ratio, tile_bits;
  TileCounts* tiles;
};

struct QList {
  u16* sums;
  i32* listed;
  i64 size;
};

// Entries from .. to of N(b), all below b or all above it, for word_root. Returns the number
// of those above b that close a triangle, with their offsets in `hits`.
template <bool kAbove>
ORCA5_INLINE i64 scan_word(const Arc* near_b, i64 from, i64 to, i32 a, u64 mb, const u64* mask,
                           QList& list, u32* hits, Moments& moments) {
  Moments m = moments;
  u16* const sums = list.sums;
  i32* const listed = list.listed;
  i64 n_q = list.size, n_hits = 0;
  for (i64 at = from; at < to; ++at) {
    __builtin_prefetch(mask + near_b[at + kAhead].to);
    const i32 c = near_b[at].to;
    const u64 mc = mask[c];
    const i64 k = popcount_word(mc), q = popcount_word(mb & mc);
    m.add_k(k, near_b[at].tri);
    m.add_q(q, k);
    if constexpr (kAbove) {
      hits[n_hits] = at;
      n_hits += static_cast<int>(mc == 0) & static_cast<int>(c != a);
    }
    if (q) {
      const u16 old = sums[c];
      listed[n_q] = c;
      n_q += old == 0;
      sums[c] = static_cast<u16>(old + q);
    }
  }
  list.size = n_q;
  moments = m;
  return n_hits;
}

// The graph in smallest-last labels, and what the passes derive from it.
struct Tables : Settings {
  bool parallel = false;
  bool small_counts = false;  // codegrees fit 16 bits
  bool direct_word = false;  // roots of degree up to 64 use word_root
  bool batch_r34 = false;  // 5-cycles are counted for kLanes roots at a time
  i64 widest = 0;  // largest degree
  std::vector<i32> original;  // input vertex at each smallest-last position
  Buffer<i32> deg;  // vertex v: degree
  Buffer<i64> ptr, later;  // row starts, and the first later neighbour in each row
  Buffer<i64> dag_ptr;  // rows of dag_adj, the later neighbours alone
  Buffer<i32> adj, dag_adj;  // entry dag_ptr[v] + i of dag_adj is arc later[v] + i
  Buffer<i64> r34_ptr;  // rows of r34_adj, which has each edge once, at its cheaper end
  Buffer<i32> r34_adj;
  Buffer<i64> cost;  // vertex v: 1 + the sum of d(u) over N(v)
  Buffer<i32> tri;  // per arc: triangles
  Buffer<Arc> arcs;  // per arc: adj and tri, then kAhead entries to prefetch from
  Buffer<i64> far_deg, far_tri;  // arc (b, c): over d in N(b)&N(c), sums of d(d)-1 and tri(c, d)
  Buffer<i64> twin;  // position of the reversed arc; from sum_base on, far_tri there
  Buffer<Opposite> around;  // vertex v: sum of edge_terms over the edges opposite to v in triangles
  Buffer<Sums> sums;
  Buffer<Side> side;
  Buffer<Base> base;
  Buffer<Shared> total;

  explicit Tables(Settings settings) : Settings(settings) {}
  ORCA5_INLINE Opposite edge_terms(i64 e) const {
    const i64 t = arcs[e].tri;
    return Opposite{far_deg[e], far_tri[e] + twin[e], t * t};
  }
  template <class T>
  ORCA5_INLINE void add(T& target, std::type_identity_t<T> value) const {
    if (parallel) {
      std::atomic_ref<T>(target).fetch_add(value, std::memory_order_relaxed);
    } else {
      target += value;
    }
  }
  ORCA5_INLINE void add_opposite(Opposite& target, const Opposite& value) const {
    if (value.squares == 0) return;  // no triangle
    add(target.deg, value.deg), add(target.tri, value.tri), add(target.squares, value.squares);
  }
  i64* raw(i64 v) const { return out + i64{original[v]} * kOrbits; }
  List near(i64 v) const { return List(adj.data() + ptr[v], deg[v]); }
};

}  // namespace
}  // namespace orca5
