# Architecture

## Hash pipeline

```
key ──► Argon2d ──► cache (256 MiB) ──► superscalar programs ──► dataset (2,181,038,016 B)
                                                                       │
input (80 B) ──► Blake2b-512 ──► seed ─────────────────────────────────┤
                                                                       ▼
                                                    scratchpad init (2 MiB)
                                                                       │
                        ┌──────────────────────────────────────────────┘
                        ▼
              for each of 8 programs:
                  generate program (seed depends on current VM registers)
                  compile  (interpreter | Cranelift | x86-64 emitter)
                  execute  2048 iterations over the scratchpad
                  seed ← next_program_seed_v1(&registers)
                        │
                        ▼
                  finalize (AES rounds + Blake2b) ──► 32-byte digest
```

Two consequences drive most of the design:

1. **The 8 programs are strictly sequential.** The seed for program *i+1* is
   computed from the VM registers after program *i* runs
   (`src/randomx/chain.rs`). All eight cannot be generated or compiled ahead of
   time, which is why code publication happens once per program rather than once
   per hash.
2. **Memory dominates.** The dataset is 2.18 GB and is read one 64-byte line per
   iteration; the 2 MiB scratchpad fits in L2/L3 so the CPU chases dependent
   latency rather than bandwidth. Any misalignment of the dataset base address
   makes every line straddle two cache lines.

## Modules

| Module | Responsibility |
|---|---|
| `crypto` | AES (AES-NI + portable fallback), Blake2b, Blake2b-Long, Blake2b generator |
| `memory` | Argon2d, cache, dataset generation, superscalar program material |
| `superscalar` | Program generator, decoder, scheduler, reciprocal, official vectors |
| `randomx` | Chain orchestration, scratchpad init, dataset, hash, finalize |
| `vm` | Opcodes, registers, interpreter, FPU, SSE2, JIT backends, scratchpad |
| `api` | Public, stable-ish surface: `Engine`, `Vm`, `Mode`, `Error` |

`api` is the only module that is part of the public contract. Everything else is
private to the crate and may change without notice.

## JIT backends

| Backend | Where | Scope | Compilation unit |
|---|---|---|---|
| Interpreter | `vm/interpreter.rs` | portable | n/a |
| `Hybrid` | `vm/jit/mod.rs`, `blocks.rs`, `runtime.rs` | Cranelift targets | per program, split into blocks |
| `Full` | `vm/jit/full.rs` | x86-64 only | whole program, custom emitter |

`Mode::Hybrid` compiles the program into Cranelift blocks; `Mode::Full` emits a
single native function that runs the inner loop. All three must produce the same
digest, and the test suite checks this.

## Executable memory and W^X

The engine never maps memory that is writable and executable at the same time.

Per program, `vm/jit/code_page.rs` performs:

```
VirtualProtect(RW)  → copy code → VirtualProtect(RX) → FlushInstructionCache
```

That is **2 protection changes and 1 instruction-cache flush per program, 16 and
8 per hash**. On Unix the equivalent is `mprotect` plus a serialising `cpuid`.
The buffer is a single 4 KiB page per worker, kept in a thread-local cache and
reused for the next program.

Because the eight programs are sequential, this count cannot be reduced by
batching. Alternatives were evaluated and rejected; see
[BENCHMARKS.md](BENCHMARKS.md#wx-analysis).

## Memory model

- **Dataset**: `Vec<[u64; 8]>` of 34,078,719 lines. `Vec` only guarantees
  8-byte alignment, so the logical view is offset by `word_offset` to land on a
  64-byte boundary when the allocator hands back a misaligned block (a 16-byte
  offset is what glibc returns for large `mmap`-backed allocations on Linux).
  On Windows, a 2 GB allocation is page-aligned and the offset is zero.
- **Scratchpad**: 2 MiB per `Vm`, allocated on VM creation. Reusing a `Vm` for
  many hashes is what keeps the cost of that allocation amortised.
- **JIT page**: one 4 KiB page per worker thread, thread-local, reused.

## Threading

`Engine` is immutable after construction and shared by reference. Each worker
thread owns a `Vm`; the JIT page and scratchpad are thread-local, so there is no
lock on the hash path. `Vm` is `Send` but not `Sync` by construction.

## Error handling

`api::Error` wraps a message string originating from the engine. Initialisation
failures (allocation, invalid key) and hashing failures are returned, not
panicked. `Mode::Full` on a light engine is an explicit error.

## What is intentionally absent

No networking, no stratum client, no mining loop, no pool integration, no
RandomX v2, no large-page support, no SIMD path beyond the baseline SSE2/AVX2
that LLVM selects. This is an engine, not a miner.
