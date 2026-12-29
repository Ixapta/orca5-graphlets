// The engine and its passes before the roots. Members with a parameter K depend on a kernel.
#pragma once

#include "orca5_v4_state.hpp"

namespace orca5 {
namespace {

struct Engine : Tables {
  using Tables::Tables;

  std::vector<i32> peel(const i64* indptr, const i32* indices);
  void relabel(WorkerPool& pool, const i64* indptr, const i32* indices);
  void orient(WorkerPool& pool);
  int count(const i64* indptr, const i32* indices, Visit visit, int threads, int grain);
  int finish(i32 v) const;

  void triangles(Worker& s, i32 a) const;
  void mirror(i32 v) const;
  template <class K>
  void links(Worker& s, i32 a) const;
  template <class K>
  void cliques(Worker& s, i32 a, const i32* ends, int size) const;
  void sum_base(i32 b) const;
  void opposites(Worker& s, i32 a) const;

  template <class K, class C>
  void root(Worker& s, i32 a) const;
  template <class K>
  void run_word(Worker& s, i32 a) const;
  template <class K, class C, Mode M>
  void run_in(Worker& s, i32 a, int row_words, i64 most) const;
  void leaf_root(i32 a) const;
  template <class C>
  void open_root(Worker& s, i32 a) const;
  template <class K>
  void word_root(Worker& s, i32 a) const;
  template <class K, class C, Mode M>
  void root_in(Worker& s, i32 a, int row_words, i64 most) const;

  void arc_terms(i32 a, i64 i, const Moments& m, i64* r, i64* hub) const;
  void face_terms(i32 a, const EdgeSum* edge, i64 f_f, i64 f_t, i64* r) const;
  void gather(const u64* rows, int words, i64 da, const EdgeSum* edge, i64* hub) const;
  void close_root(i32 a, const Outer& outer, i64 q_deg, i64* r, const i64* hub) const;
  template <class C>
  Outer outer_totals(Worker& s, i32 a, C* codeg, const i32* first, const i32* last) const;
  Outer word_totals(Worker& s, i32 a, u64* mask, const i32* first, const i32* last) const;
  template <class K>
  void flush_cycles(Worker& s) const;
};

// tri and far_deg on forward arcs, from the triangles a < b < c.
void Engine::triangles(Worker& s, i32 a) const {
  const i32* const ends = dag_adj.data() + dag_ptr[a];
  const i64 size = dag_ptr[a + 1] - dag_ptr[a], first = later[a], da = deg[a];
  if (size < 2) return;
  i32* const mark = s.counters(n);
  s.sum_a.assign(size, 0), s.sum_b.assign(size, 0);
  i64* const found = s.sum_a.data();
  i64* const degrees = s.sum_b.data();
  for (i64 i = 0; i < size; ++i) mark[ends[i]] = i + 1;
  for (i64 i = 0; i + 1 < size; ++i) {
    const i32 b = ends[i];
    const i64 db = deg[b];
    i64 here = 0, here_degrees = 0;
    i64 arc = later[b];
    for (i64 p = dag_ptr[b]; p < dag_ptr[b + 1]; ++p, ++arc) {
      const i32 c = dag_adj[p];
      const i32 m = mark[c];
      if (m == 0) continue;
      ++here, here_degrees += deg[c] - 1;
      ++found[m - 1], degrees[m - 1] += db - 1;
      add(tri[arc], 1), add(far_deg[arc], da - 1);
    }
    found[i] += here, degrees[i] += here_degrees;
  }
  for (i64 i = 0; i < size; ++i) {
    mark[ends[i]] = 0;
    if (found[i]) add(tri[first + i], found[i]), add(far_deg[first + i], degrees[i]);
  }
}

// Copies them to the backward arcs of v, sums and packs its row.
void Engine::mirror(i32 v) const {
  for (i64 p = ptr[v]; p < later[v]; ++p) tri[p] = tri[twin[p]], far_deg[p] = far_deg[twin[p]];
  Sums sum{0, 0};
  for (i64 p = ptr[v]; p < ptr[v + 1]; ++p) {
    const i32 u = adj[p], t = tri[p];
    sum.deg += deg[u] - 1, sum.tri += t;
    arcs[p] = Arc{u, t};
  }
  sums[v] = sum;
}

// far_tri on both directions, and the K4 and K5 first at a.
template <class K>
ORCA5_INLINE void Engine::links(Worker& s, i32 a) const {
  const i32* const ends = dag_adj.data() + dag_ptr[a];
  const int size = dag_ptr[a + 1] - dag_ptr[a];
  const i64 first = later[a];
  if (size < 2) return;
  i64 any = 0;
  for (int i = 0; i < size; ++i) any |= tri[first + i];
  if (any == 0 && !tiles) return;
  const bool tiled = size >= 3;
  if (tiled) s.tile.reset(size, tiles ? tile_bits : 64);

  i32* const mark = s.counters(n);
  s.sum_a.assign(size, 0), s.sum_b.assign(size, 0);
  i64* const away = s.sum_a.data();  // far_tri of (a, end)
  i64* const back = s.sum_b.data();  // far_tri of (end, a)
  i64 edges = 0;
  for (int i = 0; i < size; ++i) mark[ends[i]] = i + 1;
  for (int i = 0; i + 1 < size; ++i) {
    const i64 ab = tri[first + i];
    if (ab == 0) continue;
    const i32 b = ends[i];
    i64 arc = later[b];
    for (i64 p = dag_ptr[b]; p < dag_ptr[b + 1]; ++p, ++arc) {
      const int j = mark[dag_adj[p]] - 1;
      if (j < 0) continue;
      const i64 bc = tri[arc], ac = tri[first + j];
      away[i] += bc, back[i] += ac;
      away[j] += bc, back[j] += ab;
      add(far_tri[arc], ac), add(far_tri[twin[arc]], ab);
      ++edges;
      if (tiled) s.tile.connect(i, j);
    }
  }
  for (int i = 0; i < size; ++i) {
    mark[ends[i]] = 0;
    if (away[i]) add(far_tri[first + i], away[i]);
    if (back[i]) add(far_tri[twin[first + i]], back[i]);
  }
  if (tiled && (tiles || edges >= 3)) cliques<K>(s, a, ends, size);
}

template <class K>
ORCA5_INLINE void Engine::cliques(Worker& s, i32 a, const i32* ends, int size) const {
  s.sum_a.assign(size, 0), s.sum_b.assign(size, 0);
  i64* const k4 = s.sum_a.data();
  i64* const k5 = s.sum_b.data();
  const int words = s.tile.row_words;
  if (tiles) {
    s.tile.narrow(s.narrow);
    const i32 limit = partial_row_limit(i64{words} * 64);
    if (tiles(s.narrow.data(), size, 2 * words, limit, k4, k5)) {
      s.status = kTileBackend;
      return;
    }
  } else {
    s.both.resize(words);
    tile_cliques<K>(s.tile.bits.data(), size, words, s.both.data(), k4, k5);
  }
  i64 all4 = 0, all5 = 0;
  for (int i = 0; i < size; ++i) {
    if (k4[i]) add(total[ends[i]][kK4], k4[i] / 2);
    if (k5[i]) add(total[ends[i]][kK5], k5[i] / 3);
    all4 += k4[i], all5 += k5[i];
  }
  if (all4) add(total[a][kK4], all4 / 6);
  if (all5) add(total[a][kK5], all5 / 12);
}

void Engine::sum_base(i32 b) const {
  Base sum{};
  for (i64 p = ptr[b]; p < ptr[b + 1]; ++p) {
    const i32 c = arcs[p].to;
    const i64 bc = arcs[p].tri, dc = deg[c];
    sum.reach_deg += sums[c].deg - far_deg[p];
    sum.reach_tri += sums[c].tri - far_tri[p];
    sum.deg_deg += dc * (dc - 2);
    sum.tri_deg += bc * (dc - 2);
    sum.tri_tri += bc * (bc - 1);
    sum.far += far_tri[p];
  }
  sum.sum_deg = sums[b].deg, sum.sum_tri = sums[b].tri;
  base[b] = sum;
  side[b].fours = total[b][kK4];
  // From here on twin holds far_tri there. The forward arc writes both entries.
  for (i64 p = later[b]; p < ptr[b + 1]; ++p) {
    const i64 back = twin[p];
    twin[p] = far_tri[back];
    twin[back] = far_tri[p];
  }
}

// Gives the terms of the edges of each triangle to the vertices opposite.
void Engine::opposites(Worker& s, i32 a) const {
  const i64 size = dag_ptr[a + 1] - dag_ptr[a], first = later[a];
  if (size < 2) return;
  i64 any = 0;
  for (i64 i = 0; i < size; ++i) any |= arcs[first + i].tri;
  if (any == 0) return;
  const i32* const ends = dag_adj.data() + dag_ptr[a];
  i32* const mark = s.counters(n);
  s.own.resize(size);
  s.opposite.assign(size, Opposite{0, 0, 0});
  Opposite* const own = s.own.data();
  Opposite* const sum = s.opposite.data();
  Opposite top{0, 0, 0};
  for (i64 i = 0; i < size; ++i) mark[ends[i]] = i + 1, own[i] = edge_terms(first + i);
  for (i64 i = 0; i + 1 < size; ++i) {
    const Opposite ab = own[i];
    if (ab.squares == 0) continue;
    const i32 b = ends[i];
    Opposite here{0, 0, 0};
    i64 arc = later[b];
    for (i64 p = dag_ptr[b]; p < dag_ptr[b + 1]; ++p, ++arc) {
      const i64 j = i64{mark[dag_adj[p]]} - 1;
      if (j < 0) continue;
      top.add(edge_terms(arc));
      here.add(own[j]);
      sum[j].add(ab);
    }
    sum[i].add(here);
  }
  for (i64 i = 0; i < size; ++i) {
    mark[ends[i]] = 0;
    add_opposite(around[ends[i]], sum[i]);
  }
  add_opposite(around[a], top);
}

// Smallest-last order by bucket queue, in `original`. Returns the inverse.
std::vector<i32> Engine::peel(const i64* indptr, const i32* indices) {
  std::vector<i32> left(n), place(n);
  for (i64 v = 0; v < n; ++v) left[v] = indptr[v + 1] - indptr[v];
  std::vector<i64> start(widest + 2);
  for (i64 v = 0; v < n; ++v) ++start[left[v] + 1];
  for (i64 d = 0; d <= widest; ++d) start[d + 1] += start[d];
  std::vector<i64> fill(start);
  original.resize(n);
  for (i64 v = 0; v < n; ++v) {
    const i64 at = fill[left[v]]++;
    place[v] = at, original[at] = v;
  }
  for (i64 i = 0; i < n; ++i) {
    if (i + 8 < n) __builtin_prefetch(indptr + original[i + 8]);
    if (i + 4 < n) __builtin_prefetch(indices + indptr[original[i + 4]]);
    const i64 v = original[i];
    for (i64 p = indptr[v]; p < indptr[v + 1]; ++p) {
      const i64 u = indices[p];
      if (left[u] <= left[v]) continue;
      const i64 front = start[left[u]]++;
      const i32 other = original[front];
      std::swap(original[front], original[place[u]]);
      std::swap(place[u], place[other]);
      --left[u];
    }
  }
  return place;
}

void Engine::relabel(WorkerPool& pool, const i64* indptr, const i32* indices) {
  const std::vector<i32> place = peel(indptr, indices);
  const bool serial = pool.size() == 1;

  deg.allocate(n), ptr.allocate(n + 1), later.allocate(n);
  pool.range(n, [](i64 v) { return v; }, [&](int, i64 lo, i64 hi) {
    for (i64 v = lo; v < hi; ++v) deg[v] = indptr[original[v] + 1] - indptr[original[v]];
  });
  ptr[0] = 0;
  for (i64 v = 0; v < n; ++v) ptr[v + 1] = ptr[v] + deg[v];
  const auto load = [this](i64 v) { return ptr[v] + 4 * v; };

  adj.allocate(ptr[n]), twin.allocate(ptr[n]);
  if (serial) {
    std::vector<i64> next(ptr.data(), ptr.data() + n);
    std::copy(next.begin(), next.end(), later.data());
    for (i64 v = 0; v < n; ++v)
      for (i64 p = indptr[original[v]]; p < indptr[original[v] + 1]; ++p) {
        const i64 u = place[indices[p]];
        adj[next[u]++] = v;
        later[u] += v < u;
      }
    std::copy(ptr.data(), ptr.data() + n, next.begin());
    for (i64 v = 0; v < n; ++v)
      for (i64 p = ptr[v]; p < ptr[v + 1]; ++p) twin[p] = next[adj[p]]++;
  } else {
    pool.range(n, load, [&](int, i64 lo, i64 hi) {
      for (i64 v = lo; v < hi; ++v) {
        i32* const row = adj.data() + ptr[v];
        const i32* const from = indices + indptr[original[v]];
        const i64 size = deg[v];
        for (i64 i = 0; i < size; ++i) row[i] = place[from[i]];
        std::sort(row, row + size);
        later[v] = std::lower_bound(row, row + size, v) - adj.data();
      }
    });
  }

  dag_ptr.allocate(n + 1);
  dag_ptr[0] = 0;
  for (i64 v = 0; v < n; ++v) dag_ptr[v + 1] = dag_ptr[v] + ptr[v + 1] - later[v];
  dag_adj.allocate(dag_ptr[n]), cost.allocate(n);
  pool.range(n, load, [&](int, i64 lo, i64 hi) {
    for (i64 v = lo; v < hi; ++v) {
      std::copy(adj.data() + later[v], adj.data() + ptr[v + 1], dag_adj.data() + dag_ptr[v]);
      i64 sum = 1;
      for (i64 p = ptr[v]; p < ptr[v + 1]; ++p) sum += deg[adj[p]];
      cost[v] = sum;
      if (serial) continue;
      for (i64 p = later[v]; p < ptr[v + 1]; ++p) {
        const i32 u = adj[p];
        const i64 q = std::lower_bound(adj.data() + ptr[u], adj.data() + later[u], v) - adj.data();
        twin[p] = q, twin[q] = p;
      }
    }
  });
}

// Rows of r34_adj. Each edge is at the end that fewer walks v-u-w, w not in N[v], reach.
void Engine::orient(WorkerPool& pool) {
  const auto keeps = [this](i64 v, i64 u) {
    const i64 own = sums[v].deg - sums[v].tri, other = sums[u].deg - sums[u].tri;
    return (own != other ? own < other : v < u) && deg[u] > 1;
  };
  const auto load = [this](i64 v) { return ptr[v] + 4 * v; };
  r34_ptr.allocate(n + 1);
  r34_ptr[0] = 0;
  pool.range(n, load, [&](int, i64 lo, i64 hi) {
    for (i64 v = lo; v < hi; ++v) {
      i64 size = 0;
      if (deg[v] > 1)
        for (i64 p = ptr[v]; p < ptr[v + 1]; ++p) size += keeps(v, adj[p]);
      r34_ptr[v + 1] = size;
    }
  });
  for (i64 v = 0; v < n; ++v) r34_ptr[v + 1] += r34_ptr[v];
  r34_adj.allocate(r34_ptr[n]);
  pool.range(n, load, [&](int, i64 lo, i64 hi) {
    for (i64 v = lo; v < hi; ++v) {
      if (r34_ptr[v] == r34_ptr[v + 1]) continue;
      i32* next = r34_adj.data() + r34_ptr[v];
      for (i64 p = ptr[v]; p < ptr[v + 1]; ++p)
        if (keeps(v, adj[p])) *next++ = adj[p];
    }
  });
}

}  // namespace
}  // namespace orca5
