// Exact int64 back-substitution from per-vertex raw sums to the 73 vertex orbits.
//
// raw[j] at root x sums, over connected induced subgraphs H holding x in a fixed role
// and a fixed kind of subset S of H, the number of vertices outside H adjacent to all
// of S. It combines orbit j with orbits of denser graphlets only, so the system is
// triangular. solve_orbits derives raw 2 5 7 11 16 21 23 26 28 33 38 42 47 58 from d(x);
// the caller supplies the rest. Special cases, with u ranging over neighbours of x:
// raw[1] = sum d(u)-1, raw[3] = sum codegree(x,u), raw[22] = sum C(d(u)-1,3),
// raw[14] = K4 at x, raw[72] = K5 at x.
#pragma once

#include <cstdint>

namespace orca5 {

inline constexpr int kOrbits = 73;
// Above this degree C(d,4) or its running products could leave int64.
inline constexpr std::int64_t kMaxDegree = 80000;

// Records for orbits 3..1, 14..4 and 72..15, in the order they are solved:
// divisor, term count, then (orbit, coefficient) pairs.
inline constexpr std::int8_t kSystem[] = {
    2,0, 1,1,3,1, 1,1,3,2, 1,0, 2,1,14,6, 1,1,14,3, 1,2,13,2,14,3, 1,3,12,2,13,2,14,6, 2,1,12,2, 2,1,12,2,
    1,3,11,1,13,1,14,1, 2,3,9,2,10,1,12,2, 1,3,8,2,10,1,12,2, 1,3,8,2,9,2,12,2, 1,0, 2,1,72,12, 1,1,72,4,
    4,1,71,2, 2,1,70,6, 1,2,71,4,72,12, 1,3,70,3,71,2,72,12, 2,1,70,3, 1,3,68,1,69,4,71,2, 1,2,68,2,70,3,
    2,1,68,1, 2,3,67,2,69,8,71,4, 1,3,67,2,68,2,71,4, 1,3,65,4,68,2,70,6, 1,3,67,1,71,2,72,4,
    1,5,66,2,67,1,70,3,71,4,72,12, 3,1,65,2, 3,2,67,2,71,2, 2,3,65,2,66,1,70,3, 1,3,63,2,64,2,68,2,
    2,3,59,1,64,2,66,2, 1,3,62,4,63,2,68,2, 3,2,63,2,68,1, 2,3,62,2,64,1,68,1,
    1,7,60,1,61,2,64,2,67,2,68,2,69,8,71,4, 1,5,60,1,63,1,66,1,68,2,70,3, 1,5,59,1,63,1,65,2,68,2,70,3,
    1,3,56,3,62,2,65,2, 4,2,61,2,67,1, 2,3,59,1,60,1,66,2, 1,5,55,3,61,2,67,2,69,4,71,2,
    1,5,55,3,60,1,67,2,68,1,71,2, 1,7,54,4,59,1,60,1,65,4,66,2,68,2,70,6, 2,3,56,6,59,1,65,4,
    1,5,50,3,53,1,63,2,64,1,68,1, 1,7,49,4,51,1,53,1,62,4,63,2,64,2,68,2, 1,5,50,3,51,1,62,2,63,2,68,1,
    2,3,45,2,52,2,59,1, 2,3,51,1,52,2,59,1, 2,5,42,2,44,4,58,3,61,2,67,1,
    2,7,40,1,41,2,43,2,57,2,59,1,60,1,66,2, 1,5,39,2,43,1,56,3,59,1,65,2, 1,5,44,4,53,1,61,2,63,1,67,1,
    1,7,43,2,52,2,53,1,59,1,60,1,64,2,66,2, 1,5,43,1,51,1,59,1,62,2,65,2, 2,3,45,2,51,1,59,1,
    1,7,41,2,48,1,53,1,57,2,60,1,64,2,66,2, 2,7,40,1,48,1,52,2,57,2,59,1,64,2,66,2,
    1,7,39,2,45,2,51,1,56,6,59,1,62,4,65,4, 1,10,33,1,42,1,44,1,55,1,58,1,61,1,67,1,69,1,71,1,72,1,
    1,19,31,1,32,1,39,1,40,1,41,1,43,1,54,2,55,1,56,1,57,1,59,1,60,1,65,2,66,2,67,1,68,1,70,3,71,2,72,4,
    2,7,26,1,30,2,38,2,47,2,48,1,53,1,60,1, 2,7,26,1,28,2,37,1,47,2,48,1,51,1,60,1,
    1,7,24,1,29,1,35,2,45,2,46,2,52,2,59,1, 2,7,24,1,27,2,36,2,45,2,46,2,51,1,59,1,
    2,7,30,2,34,2,37,1,48,1,51,1,53,1,60,1, 1,7,29,1,34,2,36,2,46,2,51,1,52,2,59,1,
    1,7,27,2,34,2,35,2,45,2,51,1,52,2,59,1,
};

constexpr std::int64_t choose(std::int64_t n, int k) {
  if (n < k) return 0;
  std::int64_t r = 1;
  for (int i = 0; i < k; ++i) r = r * (n - i) / (i + 1);  // exact at every step
  return r;
}

// Solve orbits high..low in place. Returns 0, or the orbit whose division is inexact.
constexpr int back_substitute(std::int64_t* v, const std::int8_t*& eq, int high, int low) {
  for (int j = high; j >= low; --j) {
    std::int64_t value = v[j];
    const int divisor = *eq++;
    for (int terms = *eq++; terms > 0; --terms, eq += 2) value -= eq[1] * v[eq[0]];
    if (value % divisor != 0) return j;
    v[j] = value / divisor;
  }
  return 0;
}

// v holds raw sums on entry and orbit counts on return; same result code.
constexpr int solve_orbits(std::int64_t* v, std::int64_t d) {
  const std::int8_t* eq = kSystem;
  v[0] = d;
  v[2] = choose(d, 2);
  if (int bad = back_substitute(v, eq, 3, 1)) return bad;
  v[5] = v[1] * (d - 1);
  v[7] = choose(d, 3);
  v[11] = v[3] * (d - 2);
  if (int bad = back_substitute(v, eq, 14, 4)) return bad;
  v[16] = v[4] * (d - 1); v[21] = v[5] * (d - 2); v[23] = choose(d, 4);
  v[26] = v[10] * (d - 2); v[28] = v[9] * (d - 1); v[33] = v[11] * (d - 3);
  v[38] = v[8] * (d - 2); v[42] = v[13] * (d - 3); v[47] = v[12] * (d - 2);
  v[58] = v[14] * (d - 3);
  return back_substitute(v, eq, 72, 15);
}

}  // namespace orca5
