# Provenance and licensing

This document states what in this repository originates elsewhere, what is
original, and what has **not** been audited. It is written to be conservative: if
a question could not be resolved, it is listed as open rather than assumed.

## Derived from RandomX (BSD-3-Clause)

The RandomX project by tevador and contributors defines the algorithm this crate
implements. The following are **not** original to NOVA:

- The RandomX v1 algorithm, its specification and its design rationale.
- All constants: Argon2d parameters, cache and dataset sizes, program counts,
  iteration counts, instruction encodings, superscalar weights.
- The official test vectors under `tests/vectors/`, which encode the reference
  implementation's expected outputs.
- The module decomposition mirrors the reference implementation's structure
  (`crypto`, `memory`, `superscalar`, `vm`), which follows from the algorithm.

Required attribution is in [NOTICE](NOTICE). The upstream license is BSD-3-Clause
and is compatible with this project's BSD-3-Clause license.

**Not asserted:** that the Rust source text is a verbatim copy of the C++
implementation. It is a reimplementation written in Rust and validated against the
reference through differential testing. No line-by-line provenance audit of every
function against the C++ source has been performed, and one is not claimed.

## Original to NOVA

- The Rust source text in `src/` (59 files).
- The library API in `src/api.rs`.
- The measurement campaign, its protocol and its results
  ([BENCHMARKS.md](BENCHMARKS.md)).
- The documentation in this repository.

## Dependencies

Declared licenses, as published by each crate. This list was not produced by an
automated license audit and should be re-checked with `cargo deny` or
`cargo license` before any redistribution.

| Crate | Version | License |
|---|---|---|
| `cranelift-codegen` | 0.137.1 | Apache-2.0 WITH LLVM-exception |
| `cranelift-frontend` | 0.137.1 | Apache-2.0 WITH LLVM-exception |
| `cranelift-jit` | 0.137.1 | Apache-2.0 WITH LLVM-exception |
| `cranelift-module` | 0.137.1 | Apache-2.0 WITH LLVM-exception |
| `sha2` | 0.11.1 | Apache-2.0 OR MIT |
| `memmap2` (Unix) | 0.9.12 | Apache-2.0 OR MIT |
| `libc` (Linux) | 0.2.191 | Apache-2.0 OR MIT |

Transitive dependencies are pinned in `Cargo.lock`. Their licenses are not
enumerated here; see the lock file and each crate's manifest.

No dependency is used that requires a C or C++ toolchain at build time.

## What this project cannot claim

- Ownership of the RandomX algorithm or its specification.
- Superiority over the reference implementation. Measured performance is at
  parity on x86-64; no result establishes otherwise.
- That the code has been security-audited. It has not.
- That the code is free of the reference's documented rare-error class. Testing
  covered ~30,000 digests on x86-64 only.

## Open questions

1. **Authorship of AI-generated text.** The source was produced under human
   direction with substantial language-model assistance, as stated in
   [NOTICE](NOTICE). The copyright status of machine-generated text varies by
   jurisdiction and, in several, purely generated material may not be
   registrable. The human contribution — requirements, direction, selection and
   validation — is what this project claims. This has not been reviewed by a
   lawyer.
2. **No formal license audit.** The dependency table above is declarative, not
   the output of a tool run. A redistribution should run one.
3. **No third-party code review.** Nothing here has been reviewed by an
   independent party.

## Renaming note

Several tests use the byte string `"DEEPHASH"` as a key or seed, because the
reference vectors under `tests/vectors/` were generated with exactly that string.
It is **data, not an identifier**: renaming it changes the hash inputs and the
tests fail. If you rename the project, leave those literals alone, or regenerate
the vectors from the reference implementation.

## If you fork this

Keep the NOTICE file. If you redistribute a modified engine, the BSD-3-Clause
obligations on the RandomX attribution still apply, and the algorithm remains
understood as RandomX, not as your own work.
