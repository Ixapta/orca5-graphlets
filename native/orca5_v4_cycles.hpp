// Choice of the method per root, 5-cycles, and the terms shared by all methods.
#pragma once

#include "orca5_v4_prepass.hpp"

namespace orca5 {
namespace {

template <class K>
void Engine::run_word(Worker& s, i32 a) const {
  K::apart([&]() ORCA5_ABSORB { word_root<K>(s, a); });
}
template <class K, class C, Mode M>
void Engine::run_in(Worker& s, i32 a, int row_words, i64 most) const {
  K::apart([&]() ORCA5_ABSORB { root_in<K, C, M>(s, a, row_words, most); });
}

template <class K, class C>
void Engine::root(Worker& s, i32 a) const {
  using Narrow = typename K::Narrow;  // for rows of one or two words, and lists
  const i64 da = deg[a];
  side[a].pairs = 0;
  if (da == 0) return;
  if (da == 1) return leaf_root(a);
  if (base[a].sum_tri == 0) return open_root<C>(s, a);
  if (da <= 64 && direct_word) return run_word<Narrow>(s, a);
  i64 walks = 0, spread_cost = 0;
  for (i64 p = ptr[a]; p < ptr[a + 1]; ++p) {
    const i64 db = deg[arcs[p].to];
    walks += db;
    spread_cost += arcs[p].tri * db;
  }
  const int words = (da + 63) / 64;
  const i64 most = std::min(n, walks + da + 1);  // bounds the reached vertices
  static_assert(64 * kMaxDegree + 65 <= kMaxRowWords);
  if (words == 1) return run_in<Narrow, u16, Mode::kWord>(s, a, 1, most);
  // Two words cost little more than the walk that fills them.
  const bool sparse = words == 2 ? walks > 4 * spread_cost : walks * (words + 1) > 2 * spread_cost;
  if (sparse || most * words > kMaxRowWords) return run_in<Narrow, C, Mode::kSpread>(s, a, 0, most);
  if (words == 2) return run_in<Narrow, u16, Mode::kWord2>(s, a, 2, most);
  run_in<K, C, Mode::kRows>(s, a, words, most);
}

// One neighbour b, so every codegree is 1 and the sums follow from the Base of b.
void Engine::leaf_root(i32 a) const {
  const i32 b = adj[ptr[a]];
  const Base& all = base[b];
  const i64 db = deg[b], others = db - 1;
  i64* const r = raw(a);
  std::fill_n(r, kOrbits, i64{0});
  r[1] = others;
  r[4] = all.sum_deg;
  r[6] = others * (db - 2);
  r[9] = all.sum_tri;
  r[15] = all.reach_deg - others - others * others;
  r[18] = all.deg_deg + 1 - all.tri_deg + others - all.sum_deg;
  r[19] = (all.sum_deg - all.sum_tri) * (db - 2);
  r[22] = choose(others, 3);
  r[24] = all.tri_deg;
  r[27] = all.reach_tri - all.sum_tri;
  r[31] = all.sum_tri * (db - 3) / 2;
  r[39] = all.tri_tri;
  r[45] = (all.far - all.sum_tri) / 2;
}

// codeg must be zero except at distance 2, and is zero everywhere afterwards. With batch_r34 the
// cycles are left to flush_cycles.
template <class C>
Outer Engine::outer_totals(Worker& s, i32 a, C* codeg, const i32* first,
                           const i32* last) const {
  i64 k_deg = 0;
  if constexpr (sizeof(C) == sizeof(u16)) {
    if (batch_r34) {
      Lane lane = s.open_lane(n);
      for (const i32* at = first; at != last; ++at) {
        const i32 c = *at;
        const i64 k = codeg[c];
        codeg[c] = 0;
        k_deg += k * k * deg[c];
        lane.put(c, k);
      }
      s.close_lane(lane, a);
      return Outer{k_deg, 0};
    }
  }
  // Below 2^32 with 16-bit counts, where `widest` or da is small.
  using Sum = std::conditional_t<sizeof(C) == sizeof(u16), u32, u64>;
  const i32* const ends = r34_adj.data();
  const i64* const starts = r34_ptr.data();
  u64 cycles = 0;
  for (const i32* at = first; at != last; ++at) {
    if (last - at > 8) __builtin_prefetch(ends + starts[at[8]]);
    const i32 c = *at;
    const i64 k = codeg[c];
    k_deg += k * k * deg[c];
    cycles += static_cast<u64>(k) * sum_listed<Sum>(codeg, ends + starts[c], starts[c + 1] - starts[c]);
  }
  for (const i32* at = first; at != last; ++at) codeg[*at] = 0;
  return Outer{k_deg, static_cast<i64>(cycles)};
}

// The same from the masks of word_root, which are 0 at neighbours of the root.
ORCA5_INLINE Outer Engine::word_totals(Worker& s, i32 a, u64* mask, const i32* first, const i32* last) const {
  i64 k_deg = 0;
  if (batch_r34) {
    Lane lane = s.open_lane(n);
    for (const i32* at = first; at != last; ++at) {
      const i32 c = *at;
      const u64 mc = mask[c];
      if (mc == 0) continue;
      mask[c] = 0;
      const i64 k = popcount_word(mc);
      k_deg += k * k * deg[c];
      lane.put(c, k);
    }
    s.close_lane(lane, a);
    return Outer{k_deg, 0};
  }
  const i32* const ends = r34_adj.data();
  const i64* const starts = r34_ptr.data();
  i64 cycles = 0;
  for (const i32* at = first; at != last; ++at) {
    if (last - at > 8) __builtin_prefetch(ends + starts[at[8]]);
    const i32 c = *at;
    const i64 k = popcount_word(mask[c]);
    if (k == 0) continue;
    k_deg += k * k * deg[c];
    i64 sum = 0;
    for (i64 p = starts[c]; p < starts[c + 1]; ++p) sum += popcount_word(mask[ends[p]]);
    cycles += k * sum;
  }
  for (const i32* at = first; at != last; ++at) mask[*at] = 0;
  return Outer{k_deg, cycles};
}

// The 5-cycles of the batch, whose other raw sums are stored. No lane overflows, as with Sum.
template <class K>
ORCA5_INLINE void Engine::flush_cycles(Worker& s) const {
  if (s.batched == 0) return;
  u16* const counts = s.counts.need(n * kLanes);
  const i32* const listed = s.listed.data();
  const i64 size = s.n_listed;
  const i32* const ends = r34_adj.data();
  const i64* const starts = r34_ptr.data();
  const bool prefetch = kPrivateCache < n * kLaneBytes;
  alignas(32) u32 row_sums[kLanes];
  alignas(32) u64 cycles[kLanes] = {};  // in the order of r34_weigh8
  for (i64 t = 0; t < size; ++t) {
    if (t + 8 < size) __builtin_prefetch(ends + starts[listed[t + 8]]);
    const i64 c = listed[t];
    const i64 len = starts[c + 1] - starts[c];
    if (len == 0) continue;
    K::r34_accum8(counts, ends + starts[c], len, prefetch, row_sums);
    K::r34_weigh8(counts + c * kLanes, row_sums, cycles);
  }
  for (i64 t = 0; t < size; ++t) std::fill_n(counts + i64{listed[t]} * kLanes, kLanes, u16{0});
  for (int l = 0; l < s.batched; ++l) raw(s.batch[l])[34] += 2 * static_cast<i64>(cycles[l / 2 + l % 2 * 4]);
  s.n_listed = 0;
  s.batched = 0;
}

// A root in no triangle: root_in with ab, q and all sums over triangles equal to 0.
template <class C>
void Engine::open_root(Worker& s, i32 a) const {
  const i64 da = deg[a], own_deg = base[a].sum_deg;
  const i32* const row = adj.data() + ptr[a];
  const Arc* const arc = arcs.data();
  C* const codeg = s.codeg<C>(n);
  i32* const reach = s.reach.data();  // distance 2 only; no neighbour of the root is met

  i64 reached = 0;
  codeg[a] = 1;  // keeps the root out of the list
  for (i64 i = 0; i < da; ++i) {
    if (i + 2 < da) __builtin_prefetch(arc + ptr[row[i + 2]]);
    const Arc* const end = arc + ptr[row[i] + 1];
    for (const Arc* at = arc + ptr[row[i]]; at != end; ++at) {
      const i32 w = at->to;
      reach[reached] = w;
      reached += codeg[w]++ == 0;
    }
  }
  codeg[a] = 0;

  i64 r[kOrbits] = {};
  for (i64 i = 0; i < da; ++i) {
    const i32 b = row[i];
    const i64 db = deg[b], others = db - 1;
    const Arc* const end = arc + ptr[b + 1];
    i64 k_sum = 0, k_k = 0, k_t = 0;
    for (const Arc* at = arc + ptr[b]; at != end; ++at) {
      const i64 k = codeg[at->to];
      k_sum += k, k_k += k * k, k_t += k * at->tri;
    }
    const Base& all = base[b];
    const i64 c_deg = all.sum_deg + db - da, c_tri = all.sum_tri;
    const i64 path = c_deg - k_sum - c_tri;
    const i64 square = k_sum - others;
    const i64 square_k = k_k - 3 * k_sum + 2 * others;
    r[1] += others; r[22] += choose(others, 3);
    r[4] += c_deg - others; r[6] += others * (db - 2); r[8] += square; r[9] += c_tri;
    r[15] += all.reach_deg - own_deg - k_sum * others;
    r[18] += all.deg_deg - da * (da - 2) - all.tri_deg + 2 * k_sum;
    r[19] += path * (db - 2);
    r[24] += all.tri_deg;
    r[27] += all.reach_tri - k_t;
    r[31] += c_tri * (db - 3);
    r[34] -= k_t;
    r[36] += 2 * (others - k_sum) - c_deg;
    r[37] += square * (db - 2);
    r[39] += all.tri_tri;
    r[45] += all.far - c_tri;
    r[50] += square_k;
    r[51] += k_t - c_tri;

    Shared& target = total[b];
    const i64 to17 = path * (da - 1), to20 = (da - 2) * (others * da - k_sum), to35 = k_k - k_sum;
    if (to17) add(target[k17], to17);
    if (to20) add(target[k20], to20);
    if (to35) add(target[k35], to35);
    if (square_k) add(target[k49], square_k);
  }

  const Outer outer = outer_totals<C>(s, a, codeg, reach, reach + reached);
  r[18] -= outer.deg; r[36] += outer.deg;
  r[34] += 2 * outer.cycles;

  side[a].pairs = r[8];
  for (const int j : {31, 36, 45, 50}) r[j] /= 2;  // as in close_root, whose other halves are 0 here
  std::copy(r, r + kOrbits, raw(a));
}

// What the arc from a to its neighbour i adds, but for face_terms and finish.
void Engine::arc_terms(i32 a, i64 i, const Moments& m, i64* r, i64* hub) const {
  const i64 e = ptr[a] + i, da = deg[a];
  const i32 b = arcs[e].to;
  const i64 db = deg[b], ab = arcs[e].tri, others = db - 1 - ab;
  const i64 own_deg = base[a].sum_deg, own_sum = base[a].sum_tri, own_tri = own_sum / 2;
  const i64 k_sum = m.k_sum, k_k = m.k_k, k_t = m.k_t, q_sum = m.q_sum, q_q = m.q_q, q_k = m.q_k;

  // Over c in N(a)&N(b): sums of d(c)-1, tri(b, c) and tri(a, c).
  const i64 abc_deg = far_deg[e], abc_bc = far_tri[e], abc_ac = twin[e];
  const Base& all = base[b];

  // Wedges. paw = t - q, path = d(c) - k - t + q and square = k - 1 - q count the d that are in
  // N(b)&N(c), N(c) and N(a)&N(c) only. close_root adds the sums of k * d(c) and q * d(c). Of the
  // sum of q * t, S is the ab * ab here, T is in face_terms, and F in finish.
  const i64 c_deg = all.sum_deg + db - da - (abc_deg + ab);  // sum of d(c)
  const i64 c_tri = all.sum_tri - ab - abc_bc;  // sum of t
  const i64 tri_deg = all.tri_deg - ab * (da - 2) - (db - 2) * abc_bc;
  const i64 path = c_deg - k_sum - c_tri + q_sum;
  const i64 square = k_sum - others - q_sum;
  const i64 square_k = k_k - 3 * k_sum + 2 * others - q_k + 2 * q_sum;  // square * (k - 2)
  r[1] += db - 1; r[3] += ab; r[10] += ab * (db - 2); r[13] += ab * (ab - 1); r[22] += choose(db - 1, 3);
  r[4] += c_deg - others; r[6] += others * (db - 2); r[8] += k_sum - others; r[9] += c_tri;
  r[15] += all.reach_deg - (own_deg - abc_deg) - ab * all.sum_deg - (k_sum - q_sum) * (db - 1);
  r[18] += all.deg_deg - da * (da - 2) - ab * db * (db - 2) - tri_deg + 2 * (k_sum - q_sum);
  r[19] += path * (db - 2);
  r[27] += all.reach_tri - (own_sum - abc_ac) - ab * (all.sum_tri + ab) - k_t;
  r[34] += q_k - k_t;
  r[36] += 2 * (others + q_sum - k_sum) - c_deg;
  r[37] += square * (db - 2); r[50] += square_k; r[51] += k_t - c_tri + ab * ab; r[53] += square * ab;
  r[24] += tri_deg + 2 * q_sum;
  r[39] += all.tri_tri + ab + abc_bc + q_sum;  // - ab * (ab - 1) + ab * ab is ab
  r[31] += (c_tri - q_sum) * (db - 3);
  r[45] += all.far - abc_ac - c_tri + q_sum + ab * ab;
  r[40] += q_sum * (db - 3); r[59] -= q_sum + ab * ab; r[68] += q_q - q_sum;
  r[46] -= 2 * q_sum; r[63] += q_k - 2 * q_sum;
  hub[k17 * da + i] = path * (da - 1);
  hub[k20 * da + i] = (da - 2) * (others * (da - ab) - k_sum + q_sum);  // a and c exchanged
  hub[k35 * da + i] = k_k - k_sum;
  hub[k49 * da + i] = square_k;
  hub[k64 * da + i] = q_k - 2 * q_sum;
  hub[k69 * da + i] = q_q - q_sum;
  hub[k62 * da + i] -= q_sum;

  // Triangles. rim = ab - 1 - q (d in N(a)&N(b) only), tail = d(b) - ab - t + q (N(b) only).
  const i64 rim = ab * (ab - 1);
  const i64 opposite = own_tri - abc_ac;  // edges in N(a) that avoid N[b], but for those in N(b)
  r[12] += abc_bc - ab;
  r[25] += (db - ab) * (abc_deg - ab) - (db - 2) * abc_bc;
  r[32] += ((db - ab) * ab - abc_bc) * (db - 3);
  r[29] += ab * (all.sum_deg - abc_deg);
  r[43] += ab * (all.sum_tri - abc_bc);
  r[48] += (ab - 1) * (abc_deg - ab);
  r[60] += (ab - 1) * (abc_bc - ab);
  r[61] += (ab - 1) * (abc_ac - ab);
  r[41] += rim * (db - 3); r[55] += rim * (ab - 2); r[0] += rim;
  r[54] += 2 * ab - 3 * abc_bc;
  r[30] += (db - 1) * opposite; r[44] += ab * opposite;
}

// Terms with q over triangles abc. f_f and f_t: sums of q^2 and q * tri(b, c), ordered pairs b, c.
void Engine::face_terms(i32 a, const EdgeSum* edge, i64 f_f, i64 f_t, i64* r) const {
  const Arc* const own = arcs.data() + ptr[a];
  i64 f_sum = 0, f_deg = 0, f_tri = 0;
  for (i64 i = 0; i < deg[a]; ++i) {
    const i64 f = edge[i].faces;
    f_sum += f, f_deg += f * deg[own[i].to], f_tri += f * own[i].tri;
  }
  if (f_sum == 0) return;
  r[0] -= f_sum;
  r[25] += f_deg - 2 * f_sum;
  r[29] += f_deg - f_sum;
  r[32] += f_deg - 3 * f_sum;
  r[41] -= f_deg - 3 * f_sum;
  r[48] -= f_deg - 2 * f_sum;
  r[55] -= f_tri - 2 * f_sum;
  r[61] -= f_tri - f_sum;
  r[60] += f_sum - f_t;
  r[54] += 2 * f_sum - f_t;
  r[66] += f_t - 2 * f_sum;
  r[71] += f_f - f_sum;
  r[43] += f_t;
  // Each `faces` is even, so all halves are exact.
  r[2] += f_sum / 2;
  r[30] += (f_deg - f_sum) / 2;
  r[44] += f_tri / 2;
  r[57] += (f_deg - 3 * f_sum) / 2;
  r[67] += (f_tri - 2 * f_sum) / 2;
  r[27] -= f_t; r[59] -= f_t;
  r[39] += f_t; r[45] += f_t; r[51] += f_t;
}

// Sums over the neighbours b of the root that are adjacent to its neighbour i, by bit rows.
void Engine::gather(const u64* rows, int words, i64 da, const EdgeSum* edge, i64* hub) const {
  for (i64 i = 0; i < da; ++i) {
    i64 faces = 0, tail = 0;
    for (int w = 0; w < words; ++w)
      for (u64 rest = rows[i * words + w]; rest; rest &= rest - 1) {
        const EdgeSum& b = edge[i64{w} * 64 + lowest_bit(rest)];
        faces += b.faces, tail += b.tail;
      }
    hub[kEdge * da + i] = faces / 2;
    hub[k52 * da + i] = tail;
  }
}

// Adds the terms at distance 2, then stores the raw sums of a and shares out hub.
void Engine::close_root(i32 a, const Outer& outer, i64 q_deg, i64* r, const i64* hub) const {
  const i64 da = deg[a];
  const i32* const row = adj.data() + ptr[a];
  r[18] += q_deg - outer.deg; r[36] += outer.deg - q_deg; r[24] -= q_deg; r[46] += q_deg;
  r[34] += 2 * outer.cycles;
  for (i64 i = 0; i < da; ++i) {
    Shared& target = total[row[i]];
    for (int k = 0; k < kRootSlots; ++k)
      if (const i64 value = hub[k * da + i]) add(target[k], value);
  }
  side[a].pairs = r[8];
  // Summed over ordered pairs, but defined over unordered ones.
  for (const int j : {12, 31, 36, 41, 45, 46, 50, 54, 55, 63, 66, 71}) r[j] /= 2;
  std::copy(r, r + kOrbits, raw(a));
}

}  // namespace
}  // namespace orca5
