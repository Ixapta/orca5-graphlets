// C ABI of the bit-parallel 73-orbit engine. No C++ exception crosses it.
#pragma once

#include "orca5_bitset_tile.hpp"

namespace orca5 {
extern "C" {

enum Isa : int { kAuto, kScalar, kAvx2, kAvx512, kNeon };

// 0 is success; 1..72 names an orbit whose exact division left a remainder.
enum Status : int {
  kDegreeLimit = -1,
  kNoMemory = -2,
  kIsaUnsupported = -3,
  kK4Disagreement = -4,  // tile and neighbourhood counts of K4 differ
  kNoThreads = -5,
  kTileBackend = -6,
  kInvalidInput = -7,
};

// Bit (1 << isa) is set for each instruction set in the library / runnable on this CPU.
int orca5_compiled_isas(void);
int orca5_supported_isas(void);

i32 orca5_partial_row_limit(i64 row_bits);

// Contract of tile_all_edges at 32-bit word width; returns 0 on success.
using TileCounts = int(const u32* bits, i32 rows, i32 row_words, i32 row_limit, i64* k4, i64* k5);
TileCounts orca5_tile_counts_u32;  // on the host

// Input is a validated symmetric CSR with strictly increasing rows and no self-loops, and settings
// in the ranges of EngineConfig. `out` must hold n * 73 zeros. A `tiles` that is not null
// replaces the CPU clique kernel.
int orca5_engine_count(i64 n, const i64* indptr, const i32* indices, int isa, int threads, int gallop_ratio,
                       int tile_bits, int lpt_grain, TileCounts* tiles, i64* out, int* isa_used);

// The same for any `out`, with default settings and 1..64 threads. The second takes m pairs of
// vertices in any order, ignores self-loops and repetitions, and rejects vertices out of range.
constexpr int kMaxThreads = 64;
int orca5_count_orbits_csr(i64 n, const i64* indptr, const i32* indices, int isa, int threads, i64* out,
                           int* isa_used);
int orca5_count_orbits_edges(i64 n, i64 m, const i32* edges, int isa, int threads, i64* out, int* isa_used);
}
}  // namespace orca5
