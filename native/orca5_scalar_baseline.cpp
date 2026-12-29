// Single-threaded scalar 73-orbit counter: a clean-room implementation of the
// published ORCA method. It enumerates connected induced four-vertex subgraphs, reads
// the fifth vertex off degree and common-neighbour tables, counts K4 and K5 directly,
// and solves orca5_equations.hpp. Rows of `out` hold raw sums until that solve.

#include <chrono>
#include <cstdint>
#include <new>
#include <vector>

#include "orca5_equations.hpp"

namespace {

using i32 = std::int32_t;
using i64 = std::int64_t;

struct Counter {
  const i64 n;
  const i64* const ptr;
  const i32* const adj;
  i64* const out;
  std::vector<i64> deg;
  std::vector<i32> tri;               // triangles on each arc, parallel to adj
  std::vector<i32> on_a, on_b, on_c;  // triangles on arc (root, w) plus 1, or 0 if not adjacent
  std::vector<i32> codeg_a;           // common neighbours of a and w
  std::vector<i32> codeg_ab;          // common neighbours of a, b and w
  std::vector<i64> clique;            // positions in row c of the vertices completing K4

  Counter(i64 n_, const i64* ptr_, const i32* adj_, i64* out_)
      : n(n_), ptr(ptr_), adj(adj_), out(out_), deg(n_), tri(ptr_[n_]), on_a(n_), on_b(n_),
        on_c(n_), codeg_a(n_), codeg_ab(n_) {
    for (i64 v = 0; v < n; ++v) deg[v] = ptr[v + 1] - ptr[v];
  }

  i64* raw(i64 v) const { return out + v * orca5::kOrbits; }

  void mark(std::vector<i32>& on, i64 v, bool set = true) const {
    for (i64 p = ptr[v]; p < ptr[v + 1]; ++p) on[adj[p]] = set ? tri[p] + 1 : 0;
  }
    // Add `step` to table[w] once per neighbour of a (also of b, when b >= 0) adjacent to w.
  void spread(std::vector<i32>& table, i64 a, i64 b, i32 step) const {
    for (i64 p = ptr[a]; p < ptr[a + 1]; ++p) {
      const i32 u = adj[p];
      if (b >= 0 && !on_b[u]) continue;
      for (i64 q = ptr[u]; q < ptr[u + 1]; ++q) table[adj[q]] += step;
    }
  }

  void count_edge_triangles() {
    for (i64 a = 0; a < n; ++a) {
      spread(codeg_a, a, -1, 1);
      for (i64 p = ptr[a]; p < ptr[a + 1]; ++p) tri[p] = codeg_a[adj[p]];
      spread(codeg_a, a, -1, -1);
    }
  }

  // a-b-c is an induced path; every induced P4, C4, paw and diamond passes through here.
  void extend_path(i64 a, i64 b, i64 c, i64 t_ab, i64 t_bc) {
    i64 *A = raw(a), *B = raw(b), *C = raw(c);
    const i64 da = deg[a], db = deg[b], dc = deg[c], ac = codeg_a[c], abc = codeg_ab[c];
    i64 paths = 0, end_deg = 0, end_tri = 0, end_codeg = 0;
    for (i64 p = ptr[c]; p < ptr[c + 1]; ++p) {
      const i64 d = adj[p];
      if (d == b) continue;
      const i64 dd = deg[d], t_cd = tri[p], t_bd = on_b[d] - 1, t_ad = on_a[d] - 1;
      if (t_bd < 0 && t_ad < 0) {  // induced path
        ++paths;
        end_deg += dd - 1;
        end_tri += t_cd;
        end_codeg += codeg_a[d];
        raw(d)[35] += ac - 1;
      } else if (t_bd < 0) {  // 4-cycle
        A[37] += db - 2; A[51] += t_bc; A[53] += t_ab;
        if (b < d) { A[36] += dc - 2; A[50] += ac - 2; }
        if (a < c) { B[49] += ac - 2; raw(d)[62] += abc; }
      } else if (t_ad < 0) {  // paw: tail a, hub b
        A[24] += dc - 2; A[39] += t_bc - 1;
        C[25] += dd - 2; C[29] += da - 1; C[32] += db - 3; C[43] += t_ab; C[52] += codeg_a[d] - 1;
        if (c < d) {
          A[31] += db - 3; A[45] += t_cd - 1;
          B[30] += da - 1; B[44] += t_ab;
        }
      } else {  // diamond: rims a and c, hubs b and d
        A[40] += db - 3; A[59] += t_bc - 1; A[68] += abc - 1;
        B[48] += da - 2; B[60] += t_ad - 1; B[61] += t_ab - 1;
        if (b < d) { A[46] += dc - 2; A[54] += t_bd - 2; A[63] += ac - 2; }
        if (a < c) { B[41] += dd - 3; B[55] += t_bd - 2; B[64] += ac - 2; B[69] += abc - 1; }
      }
    }
    A[15] += end_deg; A[18] += paths * (dc - 2); A[19] += paths * (db - 2); A[27] += end_tri;
    A[34] += end_codeg;
    B[17] += paths * (da - 1); B[20] += paths * (dc - 2);
  }

  // Triangle a < b < c lying in q >= 1 copies of K4.
  void extend_triangle(i64 a, i64 b, i64 c, i64 q, i64 t_ab, i64 t_bc) {
    const i64 t_ac = on_a[c] - 1;
    mark(on_c, c);
    for (i64 v : {a, b, c}) raw(v)[71] += q * (q - 1);
    // Each other vertex w touching the triangle, once, by how many corners it sees.
    const auto visit = [&](i64 w) {
      if (w == a || w == b || w == c) return;
      const int seen = (on_a[w] > 0) + (on_b[w] > 0) + (on_c[w] > 0);
      raw(w)[seen == 1 ? 56 : seen == 2 ? 65 : 70] += seen == 3 ? q - 1 : q;
    };
    for (i64 p = ptr[a]; p < ptr[a + 1]; ++p) visit(adj[p]);
    for (i64 p = ptr[b]; p < ptr[b + 1]; ++p)
      if (!on_a[adj[p]]) visit(adj[p]);
    clique.clear();
    for (i64 p = ptr[c]; p < ptr[c + 1]; ++p) {
      const i64 w = adj[p];
      if (!on_a[w] && !on_b[w]) visit(w);
      if (w > c && on_a[w] && on_b[w]) clique.push_back(p);
    }
    for (const i64 p : clique) {
      const i64 d = adj[p], t_ad = on_a[d] - 1, t_bd = on_b[d] - 1, t_cd = tri[p];
      const i64 degrees = deg[a] + deg[b] + deg[c] + deg[d];
      const i64 pairs = t_ab + t_ac + t_ad + t_bc + t_bd + t_cd;
      const i64 through[4] = {t_ab + t_ac + t_ad, t_ab + t_bc + t_bd, t_ac + t_bc + t_cd,
                              t_ad + t_bd + t_cd};
      const i64 corner[4] = {a, b, c, d};
      for (int i = 0; i < 4; ++i) {
        i64* R = raw(corner[i]);
        R[14] += 1; R[57] += degrees - deg[corner[i]] - 9; R[66] += pairs - through[i] - 6;
        R[67] += through[i] - 6;
      }
      for (i64 s = ptr[d + 1] - 1; s >= ptr[d] && adj[s] > d; --s) {
        const i64 e = adj[s];
        if (on_a[e] && on_b[e] && on_c[e])
          for (i64 v : {a, b, c, d, e}) raw(v)[72] += 1;
      }
    }
    mark(on_c, c, false);
  }

  int run() {
    count_edge_triangles();
    for (i64 a = 0; a < n; ++a) {
      i64* A = raw(a);
      mark(on_a, a);
      spread(codeg_a, a, -1, 1);
      for (i64 p = ptr[a]; p < ptr[a + 1]; ++p) {
        const i64 b = adj[p], db = deg[b], t_ab = tri[p];
        A[1] += db - 1; A[3] += t_ab; A[22] += orca5::choose(db - 1, 3); A[10] += t_ab * (db - 2);
        A[13] += t_ab * (t_ab - 1);
        mark(on_b, b);
        if (t_ab) spread(codeg_ab, a, b, 1);
        for (i64 q = ptr[b]; q < ptr[b + 1]; ++q) {
          const i64 c = adj[q], t_bc = tri[q];
          if (c == a) continue;
          if (!on_a[c]) {
            A[4] += deg[c] - 1; A[6] += db - 2; A[8] += codeg_a[c] - 1; A[9] += t_bc;
            extend_path(a, b, c, t_ab, t_bc);
          } else if (b < c) {
            A[12] += t_bc - 1;
            if (a < b && codeg_ab[c]) extend_triangle(a, b, c, codeg_ab[c], t_ab, t_bc);
          }
        }
        if (t_ab) spread(codeg_ab, a, b, -1);
        mark(on_b, b, false);
      }
      spread(codeg_a, a, -1, -1);
      mark(on_a, a, false);
    }
    for (i64 v = 0; v < n; ++v)
      if (const int bad = orca5::solve_orbits(raw(v), deg[v])) return bad;
    return 0;
  }
};

}  // namespace

// `out` must hold n * 73 zeros. Returns 0; j in 1..72 if orbit j failed its remainder
// check; -1 for a degree above the int64-safe limit; -2 if memory ran out.
extern "C" int orca5_scalar_count(i64 n, const i64* indptr, const i32* indices, i64* out,
                                  i64* elapsed_ns) {
  const auto begin = std::chrono::steady_clock::now();
  for (i64 v = 0; v < n; ++v)
    if (indptr[v + 1] - indptr[v] > orca5::kMaxDegree) return -1;
  int status = 0;
  try {
    status = Counter(n, indptr, indices, out).run();
  } catch (const std::bad_alloc&) {
    return -2;
  }
  const auto spent = std::chrono::steady_clock::now() - begin;
  *elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(spent).count();
  return status;
}
