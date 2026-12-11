# Benchmarks

Every number on this page came from a measurement that was executed. Where a
figure is inherited from an earlier internal campaign rather than re-run for this
repository, it says so explicitly.

## What DEEPHASH does not do

**It does not beat the reference implementation.** Under matched conditions the
two are at parity within measurement noise. The three independent series below
bracket 100 % and none of them establishes superiority.

## Machines

| Name | CPU | Cores / threads | OS | RAM |
|---|---|---|---|---|
| `ryzen` | AMD Ryzen 7 5700U | 8 / 16 | Windows 11 | 14 GiB usable |
| `night` | Intel Core i5-10500 | 6 / 12 | Ubuntu | 8 GiB |

Results from the two machines are **not** comparable and are never mixed.

## Method (`ryzen`, headline numbers)

- One dataset per process, generated before timing, excluded from the clock.
- One warm-up hash per worker per condition, excluded from the clock.
- Fixed work per sample (a count of hashes), not a wall-clock window, so both
  engines do exactly the same amount of work.
- Worker start synchronised with a barrier; the clock runs from the barrier to
  the join of all workers.
- Only complete digests are counted.
- Runs alternate between engines; a discarded warm-up pair precedes each series.
- Security flags matched: the reference is measured with `SECURE` enabled, which
  is the setting that makes it use W^X like DEEPHASH does.

`DEEPHASH` was built with `rustc 1.100.1`, `--release`, `-C target-cpu=native`.

## Results (`ryzen`, 6 workers)

Three independent series, each with a discarded warm-up:

| Series | DEEPHASH (median H/s) | Reference (median H/s) | Ratio |
|---|---:|---:|---:|
| A — 5 pairs × 2 samples | 933.5 (MAD 29.2) | 928.3 (MAD 17.5) | **100.6 %** |
| D — 6 pairs × 1 sample | 883.7 (MAD 24.9) | 903.1 (MAD 14.6) | **97.8 %** |
| E — 3 alternating rounds | 954.4 | 984.6 | **96.9 %** |

Ratio range across series: **96.5 – 101.9 %**. Median behaviour: parity.

There is a strong time trend within a session (both engines moved from roughly
830 to 1080 H/s over minutes as the machine settled), which is larger than the
difference between the engines. That is why the design uses alternating pairs
and per-pair ratios instead of comparing medians taken at different times.

## Cost of W^X in the reference

Measured on the same machine by toggling the reference's `SECURE` flag, which
switches it between W^X and RWX:

| Reference setting | Median H/s |
|---|---:|
| `SECURE = 1` (W^X) | 923.7 |
| `SECURE = 0` (RWX) | 1010.5 |
| **Cost of W^X** | **8.59 %** |

Implication: any comparison that lets the reference run without `SECURE` is
giving it an 8.59 % advantage for free.

## Confounders that were removed

| Confounder | Effect | Evidence |
|---|---|---|
| Reference measured with `SECURE` off | inflated the reference by ~8.6 % | table above |
| DEEPHASH measured with an older build | understated DEEPHASH by ~14 % | 113.9 / 113.8 / 114.3 % across three rounds |
| Dataset base misaligned (Linux only) | cost DEEPHASH 21–26 % | see below |

An earlier measurement of 74.9 % was the combination of the last two: an older
binary against a reference running RWX. With both corrected the same machine
reports parity. That history is included because it is the reason to distrust
single-number comparisons.

## Dataset alignment (`night`, inherited)

Measured on the Linux machine in an earlier campaign, not re-run for this
repository:

- Paired A/B of the allocator, 4 workers, 8 pairs: **+25.86 %** (95 % CI
  +22.59 to +28.35), 8/8 pairs positive.
- Factorial 2×2 crossing engine (`deephash` / `official`) with dataset owner
  (`deephash` / `official`), 8 pairs per cell: with the **same dataset address**
  the official is only **3.94 %** faster (95 % CI 3.06 – 6.62). With its own
  dataset, 4.25 %.

Interpretation: most of the historical gap was the dataset allocation, not the
engine. On Windows the mechanism has no effect, because a 2 GB allocation is
already page-aligned; verified by running with alignment disabled and observing
residue 0 mod 64 anyway.

## Scaling

A 1 / 2 / 4 / 6 / 8 worker sweep was run on `ryzen` but is **not reported as a
result**: it was non-monotonic (the reference was slower at 8 workers than at 6)
and used a single repetition per configuration under a drifting thermal state.
It needs a proper randomised, repeated protocol before any claim is made.

## W^X analysis

Per hash: 8 programs × (`VirtualProtect(RW)` + copy + `VirtualProtect(RX)` +
`FlushInstructionCache`) = **16 protection changes and 8 flushes**.

The obvious optimisation — compile all eight programs first and publish them in
one page flip — is **impossible**: `src/randomx/chain.rs` derives the next
program's seed from the VM registers after the current program executes. The
programs cannot be known ahead of time.

Double buffering does not help either: two alternating pages still need one
RW→RX when writing and one RX→RW when recycling, so the steady-state count is
unchanged. Allocating fresh pages per hash trades protection changes for frees.

Removing `FlushInstructionCache` would be a security-relevant change with no
proof of equivalence. It was not attempted.

**Decision: keep the current design.** No safe reduction was identified.

## Reproducing

```bash
cargo build --release
cargo test --release          # 251 passed, 13 ignored
cargo run --release -- vector # official test vector through the light cache
cargo run --release -- bench --threads 6 --count 4096 --samples 3
```

The reference comparison requires a build of the official RandomX library and a
harness that can drive it. That harness is not part of this crate, and the
reference binary used for these measurements was a prebuilt artifact whose
compile flags are unknown. This is a reproducibility limitation and is stated
here rather than hidden: the *relative* figures above are meaningful, an
absolute replication of the reference side is not guaranteed.
