// Roots in triangles, by one word per vertex or by a mode of root_in, and the passes.
#pragma once

#include "orca5_v4_cycles.hpp"

namespace orca5 {
namespace {

// As scan_word, with one bit row per reached vertex.
template <class K, Mode M, bool kAbove, class C>
ORCA5_INLINE i64 scan_rows(const Arc* near_b, i64 from, i64 to, i32 a, const C* codeg,
                           const i32* slot, const u64* rows, const u64* row_b, int words, i64* outer_q,
                           u32* hits, Moments& moments) {
  Moments m = moments;
  i64 n_hits = 0;
  for (i64 at = from; at < to; ++at) {
    if constexpr (M == Mode::kWord) __builtin_prefetch(codeg + near_b[at + kAhead].to);
    const i32 c = near_b[at].to;
    const i64 k = codeg[c];
    m.add_k(k, near_b[at].tri);
    if constexpr (kAbove) {
      hits[n_hits] = at;
      n_hits += static_cast<int>(k == 0) & static_cast<int>(c != a);
    }
    if (k > 1) {  // with k = 1, b is the only common neighbour of a and c, and q is 0
      const i64 place = slot[c];
      const i64 q = overlap<K, static_cast<int>(M)>(row_b, rows + place * words, words);
      m.add_q(q, k);
      outer_q[place] += q;
    }
  }
  moments = m;
  return n_hits;
}

// A root of degree 2 to 64 in a small graph. mask[w] is N(a) & N(w) as bits, kept only at distance 2
// once the root is set up, so a zero in N(b) marks N[a].
template <class K>
ORCA5_INLINE void Engine::word_root(Worker& s, i32 a) const {
  const i64 da = deg[a];
  const i32* const row = adj.data() + ptr[a];
  const Arc* const arc = arcs.data();
  if (!s.q_list.data()) s.q_list.allocate(n + 1);
  u64* const mask = s.mask.need(n);
  u16* const outer_q = s.word_q.need(n);
  i32* const q_list = s.q_list.data();
  u64* const near_mask = s.near_mask;
  i32* const slot = s.slot.data();  // of neighbours of the root only
  i32* const reach = s.reach.data();
  u32* const hits = s.hits.data();
  EdgeSum* const edge = s.edge.data();

  i64 reached = 0;
  mask[a] = 1;  // keeps the root out of the list
  for (i64 i = 0; i < da; ++i) {
    const u64 bit = u64{1} << i;
    slot[row[i]] = i;
    if (i + 2 < da) __builtin_prefetch(arc + ptr[row[i + 2]]);
    const Arc* const end = arc + ptr[row[i] + 1];
    for (const Arc* at = arc + ptr[row[i]]; at != end; ++at) {
      __builtin_prefetch(mask + at[kAhead].to, 1);
      const i32 w = at->to;
      const u64 seen = mask[w];
      reach[reached] = w;
      reached += seen == 0;
      mask[w] = seen | bit;
    }
  }
  for (i64 i = 0; i < da; ++i) {
    near_mask[i] = mask[row[i]];
    mask[row[i]] = 0;
    edge[i] = EdgeSum{0, 0};
  }
  mask[a] = 0;

  i64* const hub = s.hub.data();
  std::fill_n(hub, kRootSlots * da, i64{0});
  // Columns of hub in 32 bits: 2016 triangles with q up to 62, and kMaxDirect vertices with a sum
  // of q up to 64 * 62.
  static_assert(kMaxDirect * 64 * 62 <= i64{UINT32_MAX});
  alignas(32) u32 hub_face[64] = {};
  alignas(32) u32 hub_q[64] = {};
  i64 r[kOrbits] = {};  // 0 and 2 are read by finish and overwritten by the solve
  const i64 first_later = later[a] - ptr[a];
  i64 f_f = 0, f_t = 0;
  QList list{outer_q, q_list, 0};

  for (i64 i = 0; i < da; ++i) {
    const i32 b = row[i];
    const i64 db = deg[b];
    const Arc* const near_b = arc + ptr[b];
    const u64 mb = near_mask[i];
    Moments m{};
    if (mb == 0) {
      for (i64 at = 0; at < db; ++at) {
        __builtin_prefetch(mask + near_b[at + kAhead].to);
        m.add_k(popcount_word(mask[near_b[at].to]), near_b[at].tri);
      }
    } else {
      // The triangles with b < c are all in the second part.
      const i64 middle = later[b] - ptr[b];
      scan_word<false>(near_b, 0, middle, a, mb, mask, list, hits, m);
      const i64 n_hits = scan_word<true>(near_b, middle, db, a, mb, mask, list, hits, m);
      i64 faces = 0;
      for (i64 t = 0; t < n_hits; ++t) {
        const Arc& bc = near_b[hits[t]];
        const i64 j = slot[bc.to];
        const u64 both = mb & near_mask[j];
        if (both == 0) continue;
        const i64 q = popcount_word(both);
        faces += q, edge[j].faces += q;
        f_f += 2 * q * q, f_t += 2 * q * bc.tri;
        if (i < first_later) continue;  // each triangle once, as a < b < c
        scatter_add<K>(hub_face, both, q, static_cast<u32>(q));
      }
      edge[i].faces += faces;
    }
    edge[i].tail = m.k_sum - (db - 1 - arc[ptr[a] + i].tri);
    arc_terms(a, i, m, r, hub);
  }
  face_terms(a, edge, f_f, f_t, r);
  gather(near_mask, 1, da, edge, hub);

  i64 q_deg = 0;
  for (i64 t = 0; t < list.size; ++t) {
    const i32 c = q_list[t];
    const u32 q = outer_q[c];
    outer_q[c] = 0;
    q_deg += i64{q} * deg[c];
    const u64 mc = mask[c];
    scatter_add<K>(hub_q, mc, popcount_word(mc), q);
  }
  for (i64 i = 0; i < da; ++i) hub[kFace * da + i] += hub_face[i], hub[k62 * da + i] += hub_q[i];

  const Outer outer = word_totals(s, a, mask, reach, reach + reached);
  close_root(a, outer, q_deg, r, hub);
}

template <class K, class C, Mode M>
ORCA5_INLINE void Engine::root_in(Worker& s, i32 a, int row_words, i64 most) const {
  const int words = M == Mode::kWord ? 1 : M == Mode::kWord2 ? 2 : row_words;
  const i64 da = deg[a];
  const i32* const row = adj.data() + ptr[a];
  const Arc* const arc = arcs.data();
  C* const codeg = s.codeg<C>(n);
  i32* const slot = s.slot.data();
  i32* const reach = s.reach.data();
  i64* const outer_q = s.outer_q.need(most);
  u32* const hits = s.hits.data();
  EdgeSum* const edge = s.edge.data();
  i32* spread = nullptr;
  u32* wide = nullptr;
  u64* rows = nullptr;

  // Slots 0 .. da-1 are neighbours, da is the root, the rest go by order of reach.
  for (i64 i = 0; i < da; ++i) codeg[row[i]] = 1, slot[row[i]] = i, reach[i] = row[i];
  codeg[a] = 1, slot[a] = da, reach[da] = a;
  i64 reached = da + 1;
  if constexpr (M == Mode::kSpread) {
    spread = s.counters(n);
    wide = s.wide.data();
  } else {
    rows = s.rows.need(most * words);
    std::fill_n(rows, reached * words, u64{0});
  }
  for (i64 i = 0; i < da; ++i) {
    const u64 bit = u64{1} << (i % 64);
    const i64 word = i / 64;
    if (i + 2 < da) __builtin_prefetch(arc + ptr[row[i + 2]]);
    const Arc* const end = arc + ptr[row[i] + 1];
    for (const Arc* at = arc + ptr[row[i]]; at != end; ++at) {
      const i32 w = at->to;
      if constexpr (M == Mode::kWord) {
        // Without a branch, as the outcomes alternate at random.
        __builtin_prefetch(codeg + at[kAhead].to, 1);
        __builtin_prefetch(slot + at[kAhead].to, 1);
        const C k = codeg[w];
        const i64 known = slot[w];  // unused if w is new
        const i64 place = k == 0 ? reached : known;
        const u64 keep = -static_cast<u64>(k != 0);
        reach[reached] = w;
        slot[w] = static_cast<i32>(place);
        rows[place] = (rows[place] & keep) | bit;
        codeg[w] = static_cast<C>(k + 1);
        reached += k == 0;
      } else {
        if (codeg[w]++ == 0) {
          slot[w] = reached, reach[reached] = w;
          if constexpr (M == Mode::kWord2) {
            rows[2 * reached] = 0, rows[2 * reached + 1] = 0;
          } else if constexpr (M == Mode::kRows) {
            std::fill_n(rows + reached * words, words, u64{0});
          }
          ++reached;
        }
        if constexpr (M != Mode::kSpread) rows[i64{slot[w]} * words + word] |= bit;
      }
    }
  }
  // From here on a zero codegree in N(b) marks N[a].
  for (i64 i = 0; i < da; ++i) codeg[row[i]] = 0, edge[i] = EdgeSum{0, 0};
  codeg[a] = 0;
  std::fill_n(outer_q, reached, i64{0});

  i64* const hub = s.hub.data();
  std::fill_n(hub, kRootSlots * da, i64{0});
  i64* const hub_edge = hub + kEdge * da;
  i64* const hub_tail = hub + k52 * da;
  i64* const hub_face = hub + kFace * da;
  i64* const hub_q = hub + k62 * da;
  Tally tally_face{};
  Tally tally_q{};
  if constexpr (M != Mode::kSpread) {
    const i64 lanes = i64{words} * 64;
    u32* const part = s.tallies.need(2 * lanes);
    std::fill_n(part, 2 * lanes, u32{0});
    tally_face = Tally{part, hub_face, da, UINT32_MAX};
    tally_q = Tally{part + lanes, hub_q, da, UINT32_MAX};
  }

  i64 r[kOrbits] = {};
  const i64 first_later = later[a] - ptr[a];
  i64 q_total = 0, f_f = 0, f_t = 0;

  for (i64 i = 0; i < da; ++i) {
    const i32 b = row[i];
    const i64 db = deg[b], ab = arc[ptr[a] + i].tri;
    const Arc* const near_b = arc + ptr[b];
    Moments m{};

    if (ab == 0) {
      for (i64 at = 0; at < db; ++at) m.add_k(codeg[near_b[at].to], near_b[at].tri);
    } else if constexpr (M == Mode::kSpread) {
      i64 n_hits = 0, n_wide = 0;
      for (i64 at = 0; at < db; ++at) {
        const i32 c = near_b[at].to;
        const i64 k = codeg[c];
        m.add_k(k, near_b[at].tri);
        hits[n_hits] = at;
        n_hits += static_cast<int>(k == 0) & static_cast<int>(c != a);
        wide[n_wide] = at;
        n_wide += k > 1;  // else q is 0
      }
      s.common.resize(n_hits);
      for (i64 t = 0; t < n_hits; ++t) s.common[t] = near_b[hits[t]].to;
      for (const i32 u : s.common)
        for (i64 p = ptr[u]; p < ptr[u + 1]; ++p) ++spread[adj[p]];
      for (i64 t = 0; t < n_wide; ++t) {
        const i32 c = near_b[wide[t]].to;
        const i64 q = spread[c];
        m.add_q(q, codeg[c]);
        outer_q[slot[c]] += q;
      }
      // Each triangle is met in both orders of b and c.
      i64 faces = 0;
      for (i64 t = 0; t < n_hits; ++t) {
        const Arc& bc = near_b[hits[t]];
        const i64 q = spread[bc.to];
        if (q == 0) continue;
        faces += q, f_f += q * q, f_t += q * bc.tri;
        if (i < first_later || bc.to < b) continue;  // as in word_root
        K::common(s.common, near(bc.to), gallop_ratio, &s.face);
        for (const i32 x : s.face) hub_face[slot[x]] += q;
      }
      for (const i32 u : s.common)
        for (i64 p = ptr[u]; p < ptr[u + 1]; ++p) spread[adj[p]] = 0;
      edge[i].faces = faces;
      const i64 k4_edge = faces / 2, tail = m.k_sum - (db - 1 - ab);
      if (k4_edge | tail)
        for (const i32 u : s.common) hub_edge[slot[u]] += k4_edge, hub_tail[slot[u]] += tail;
    } else {
      const u64* const row_b = rows + i * words;
      const i64 middle = later[b] - ptr[b];
      scan_rows<K, M, false>(near_b, 0, middle, a, codeg, slot, rows, row_b, words, outer_q, hits, m);
      const i64 n_hits =
          scan_rows<K, M, true>(near_b, middle, db, a, codeg, slot, rows, row_b, words, outer_q, hits, m);
      i64 faces = 0;
      for (i64 t = 0; t < n_hits; ++t) {
        const Arc& bc = near_b[hits[t]];
        const i64 j = slot[bc.to];
        const u64* const row_c = rows + j * words;
        const i64 q = overlap<K, static_cast<int>(M)>(row_b, row_c, words);
        if (q == 0) continue;
        faces += q, edge[j].faces += q;
        f_f += 2 * q * q, f_t += 2 * q * bc.tri;
        if (i < first_later) continue;  // as in word_root
        const u32 value = tally_face.admit(q);  // all of q, which is below the degree
        for (int w = 0; w < words; ++w) {
          const u64 both = row_b[w] & row_c[w];
          scatter_add<K>(tally_face.part + i64{w} * 64, both, popcount_word(both), value);
        }
      }
      edge[i].faces += faces;
    }
    edge[i].tail = m.k_sum - (db - 1 - ab);
    q_total += m.q_sum;
    arc_terms(a, i, m, r, hub);
  }
  face_terms(a, edge, f_f, f_t, r);
  if constexpr (M != Mode::kSpread) gather(rows, words, da, edge, hub);

  i64 q_deg = 0;
  if (q_total) {
    for (i64 at = da + 1; at < reached; ++at) {
      const i64 q = outer_q[at];
      if (q == 0) continue;
      q_deg += q * deg[reach[at]];
      if constexpr (M != Mode::kSpread) {
        for (u64 left = q; left != 0;) {  // one round, unless q takes more than 32 bits
          const u32 value = tally_q.admit(left);
          left -= value;
          for (int w = 0; w < words; ++w) {
            const u64 lanes = rows[at * words + w];
            scatter_add<K>(tally_q.part + i64{w} * 64, lanes, popcount_word(lanes), value);
          }
        }
      }
    }
    if constexpr (M == Mode::kSpread)
      for (i64 i = 0; i < da; ++i)
        for (i64 p = ptr[row[i]]; p < ptr[row[i] + 1]; ++p) hub_q[i] += outer_q[slot[adj[p]]];
  }
  if constexpr (M != Mode::kSpread) tally_face.spill(), tally_q.spill();
  const Outer outer = outer_totals<C>(s, a, codeg, reach + da + 1, reach + reached);
  close_root(a, outer, q_deg, r, hub);
}

template <class K>
void run_cycles(const Engine& e, Worker& s) {
  K::apart([&]() ORCA5_ABSORB { e.template flush_cycles<K>(s); });
}

// A batch is flushed after its last root is stored.
template <class K, class C>
void visit_roots(const Engine& e, Worker& s, const i32* first, const i32* last) {
  for (const i32* at = first; at != last; ++at) {
    e.template root<K, C>(s, *at);
    if (s.batched == kLanes) run_cycles<typename K::Narrow>(e, s);
  }
}

template <class K>
void visit(const Job& job) {
  const Engine& e = job.e;
  Worker& s = job.s;
  const i32* at = job.first;
  const i32* const last = job.last;
  switch (job.pass) {
    case Pass::kTriangles:
      for (; at != last; ++at) e.triangles(s, *at);
      break;
    case Pass::kMirror:
      for (i64 v = job.lo; v < job.hi; ++v) e.mirror(v);
      break;
    case Pass::kLinks:
      K::apart([&]() ORCA5_ABSORB {
        for (; at != last && s.status == 0; ++at) e.template links<K>(s, *at);
      });
      break;
    case Pass::kBases:
      for (i64 v = job.lo; v < job.hi; ++v) e.sum_base(v);
      break;
    case Pass::kOpposites:
      for (; at != last; ++at) e.opposites(s, *at);
      break;
    case Pass::kRoots:
      if (e.small_counts) {
        visit_roots<K, u16>(e, s, at, last);
      } else {
        visit_roots<K, u32>(e, s, at, last);
      }
      break;
    case Pass::kCycles:
      run_cycles<typename K::Narrow>(e, s);
      break;
    case Pass::kSolve:
      for (i64 v = job.lo; v < job.hi && s.status == 0; ++v) {
        if (v + 4 < job.hi) {  // output rows are in input order
          const i64* const ahead = e.raw(v + 4);
          for (int j = 0; j < kOrbits; j += 8) __builtin_prefetch(ahead + j, 1);
        }
        s.status = e.finish(v);
      }
      break;
  }
}

}  // namespace
}  // namespace orca5
