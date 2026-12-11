# DEEPHASH

An independent implementation of the **RandomX v1** proof-of-work algorithm in
pure Rust, with no C or C++ build or runtime dependency.

DEEPHASH targets the same consensus function that Monero mainnet uses today
(RandomX v1; RandomX v2 is **not** implemented). It provides both the full-memory
and light modes, two JIT backends, and a small library API.

> **Read this before using it.**
> DEEPHASH is an **experimental** engine. It is correct against the reference on
> x86-64, and it is **not faster** than the reference implementation. If you need
> production RandomX, use the [official implementation](https://github.com/tevador/RandomX).
> DEEPHASH is published as a worked example of an independently written engine and
> of the measurement campaign that validated it.

---

## Status

| Property | State |
|---|---|
| RandomX v1 | Implemented; digests match the reference byte for byte |
| RandomX v2 | **Not implemented** |
| Full mode (2.18 GB dataset) | Implemented, validated |
| Light mode (256 MiB cache) | Implemented, validated |
| JIT | Two paths: Cranelift (`hybrid`) and a custom x86-64 emitter (`full`) |
| W^X | Always enforced; never RWX |
| Platforms tested | Windows x86-64 (run), Linux x86-64 (run, earlier campaign) |
| ARM64 | **Untested on hardware.** Code is target-gated but unvalidated |
| Public API | Yes, but `0.x`: expect breaking changes |

## Verified results

All figures below were produced by measurements that were actually executed. The
machine for the headline numbers was an AMD Ryzen 7 5700U (8C/16T), Windows 11,
Rust 1.100.1, 6 worker threads, `-C target-cpu=native`.

| Claim | Result | How |
|---|---|---|
| Cryptographic correctness | **29,976 digests** byte-identical to the reference | Differential replay of identical nonce ranges, compared as raw bytes |
| Official test vectors | Pass (key `000` and key `001`) | `cargo test`, plus `deephash vector` |
| Test suite | **251 passed, 0 failed, 13 ignored** | `cargo test --release` |
| Throughput vs reference | **~98 %** (three series: 96.5 %, 97.8 %, 100.6 %) | Alternating paired runs, security flags matched |
| Cost of W^X in the reference | **8.59 %** | Reference measured with `SECURE` on and off |

**DEEPHASH does not beat RandomX.** The three independent series bracket parity
and none establishes superiority. See [BENCHMARKS.md](BENCHMARKS.md) for the raw
protocol, the variance, and the confounders that were removed (a mismatched
`SECURE` flag and a slower build accounted for most of an apparent 25 % gap in
earlier measurements).

## Quick start

Requires Rust 1.85 or newer.

```bash
cargo build --release
cargo test --release
```

On Windows with the MSVC toolchain you need the Visual Studio C++ build tools
(the linker). With the GNU toolchain you need MinGW-w64 (`as.exe` and
`dlltool.exe` on `PATH`), because `rustc` invokes `dlltool` to build import
libraries.

### CLI

```bash
# Official test vector through the 256 MiB cache
deephash vector

# One hash, full dataset
deephash hash --input "This is a test"

# Light mode, interpreter
deephash hash --light --mode interpreter --input "This is a test"

# Local throughput
deephash bench --threads 6 --count 4096 --samples 3
```

### Library

```rust
use deephash::{Engine, Mode};

let engine = Engine::full(b"test key 000", 6)?;   // ~2.18 GB resident
let mut vm = engine.vm(Mode::Hybrid)?;            // one VM per thread
let digest = vm.hash(b"This is a test")?;
```

`Engine` is read-only after construction and can be shared across threads.
Each thread creates its own `Vm`, which owns a 2 MiB scratchpad.

Use `Engine::light(key)` instead of `Engine::full(key, threads)` to verify with
the 256 MiB cache. See [`examples/hash.rs`](examples/hash.rs) for a complete
program that compares all three execution modes.

## Execution modes

| Mode | Backend | Scope | Notes |
|---|---|---|---|
| `Interpreter` | Rust interpreter | Fully portable | Reference for correctness; slowest |
| `Hybrid` | Cranelift | Portable to any Cranelift target | Default; per-block compilation |
| `Full` | Custom x86-64 emitter | **x86-64 only** | Fastest; requires a full dataset |

All three modes produce identical digests. `Mode::Full` on a light engine is
rejected with an error rather than silently falling back.

## Known limitations

- **Not faster than the reference.** At parity on x86-64 with matched security
  settings.
- **RandomX v2 is not implemented.** Monero mainnet still uses v1 as of
  December 2026.
- **ARM64 is untested.** Cranelift makes it plausible; nothing here proves it.
- **No large-page support.** The dataset uses ordinary pages.
- **The reference used for differential testing was a prebuilt binary whose
  exact compile flags are unknown.** See [BENCHMARKS.md](BENCHMARKS.md).
- **Testing scope.** Correctness is established over ~30k digests, not over the
  reference's documented rare-error class (about 1 in 268 million inputs on
  ARM/RISC-V).
- **`0.x` API.** No stability guarantee yet.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — module layout, data flow, JIT and memory.
- [BENCHMARKS.md](BENCHMARKS.md) — protocol, results, variance, confounders.
- [PROVENANCE.md](PROVENANCE.md) — licenses, derivation, what is and is not ours.

## License

BSD-3-Clause. The algorithm, its constants and its test vectors are derived from
the RandomX project by tevador and contributors (also BSD-3-Clause); see
[NOTICE](NOTICE) for the required attribution.

## Authorship

The source text was produced under human direction with heavy assistance from
large language models. The human contributor set the requirements, directed the
work, and commissioned the validation. This is stated plainly because it changes
how you should read the code and the claims: the measurements are real and
reproducible, and the documents say which claims are verified and which are not.
