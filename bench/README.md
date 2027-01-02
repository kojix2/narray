# SIMD benchmarks

Build from the repository root with the same release compiler and target for
both runs. The optional arguments are positive element counts.

```sh
crystal build --release bench/simd.cr -o /tmp/simd
crystal build --release -D narray_disable_avx2 bench/simd.cr -o /tmp/portable
/tmp/simd 128 1024 16384 262144
/tmp/portable 128 1024 16384 262144
```

The flag disables NArray's runtime AVX2 branches. LLVM auto-vectorization,
cache detection and optional BLAS remain independent. Use the same benchmark
on two revisions to measure changes to portable loops.

Each row reports the median nanoseconds per input element over nine timed
batches after one warm-up. Input construction and reference checks are outside
the timer. The measurements include output allocation and one result read per
call. The final column consumes these reads. Compare GC and arena rows
separately. Arena batches reuse memory through nested scopes. Alternate the
order of the binaries across several runs on an idle machine. Include sizes
larger than the last-level cache when studying memory traffic.

## Apple Silicon

On macOS arm64, `-D narray_disable_neon` selects the portable floating-point
`minmax` and `ptp` loop and disables NArray's tiled matrix multiplication.
LLVM can still emit NEON instructions in portable loops. The flag leaves
optional BLAS and Linux AVX2 dispatch unchanged.

Build both variants from the same revision without BLAS. Use `--emit=asm`
to inspect the generated code.

```sh
crystal build --release --no-debug bench/simd.cr -o /tmp/simd
crystal build --release --no-debug -D narray_disable_neon bench/simd.cr -o /tmp/simd-portable
crystal build --release --no-debug bench/matmul.cr -o /tmp/matmul
crystal build --release --no-debug -D narray_disable_neon bench/matmul.cr -o /tmp/matmul-portable
/tmp/simd 128 1024 16384 262144
/tmp/simd-portable 128 1024 16384 262144
/tmp/matmul
/tmp/matmul-portable
```

`matmul.cr` checks every output against sequential multiplication before
timing. It reports median nanoseconds per matrix product over nine batches
after warm-up, using arena storage. The dimensions describe
`[rows, length] × [length, cols]`. The 16 × 16 × 20, 32 × 32 × 28 and
64 × 64 × 60 cases exercise the narrow Float64 tile. Float32 uses the general
loop for these same shapes.

The manual [Compare Apple Silicon kernels](../.github/workflows/bench-neon.yml)
workflow runs both builds five times in alternating order on one macOS runner.
It logs GC timings for `minmax` and `ptp` at 16,384 and 262,144 elements
and the full matrix benchmark. It compares row labels and checksums
without imposing a timing threshold.

### Same-revision comparison on Apple M1 (Virtual)

This [macOS 26 arm64 run](https://github.com/kojix2/narray/actions/runs/52529325679)
used `e1580a5`, Crystal 1.22.3, LLVM 15.0.7 and no BLAS. Each ratio divides
the median time with `-D narray_disable_neon` by the default build's median
time across five processes per build. Checksums matched in all five pairs.

| Operation | Input | Float32 | Float64 |
|---|---|---:|---:|
| `minmax` (GC) | 16,384 elements | 8.20× | 3.82× |
| `minmax` (GC) | 262,144 elements | 8.52× | 3.82× |
| `ptp` (GC) | 16,384 elements | 7.82× | 4.12× |
| `ptp` (GC) | 262,144 elements | 8.76× | 4.25× |
| `matmul` | 16 × 16 × 20 | 1.00× | 3.32× |
| `matmul` | 32 × 32 × 28 | 0.88× | 3.38× |
| `matmul` | 64 × 64 × 60 | 1.12× | 2.23× |

The Float32 matrix cases use the same general loop in both builds. Their
ratios illustrate the variation observed on this shared runner.

### Revision comparison on Apple M2

On an Apple M2 with Crystal 1.22.3, LLVM 23.1.8 and BLAS disabled, the
following ratios compare the median times for `8f24f97` and `ad7a7fe` over
five processes per build in alternating order. Checksums matched.

| Operation | Input | Float32 | Float64 |
|---|---|---:|---:|
| `minmax` (GC) | 16,384 elements | 15.99× | 8.00× |
| `ptp` (GC) | 16,384 elements | 16.06× | 8.00× |
| `matmul` | 16 × 16 × 16 | 3.71× | 2.68× |
| `matmul` | 32 × 32 × 32 | 3.29× | 2.29× |
| `matmul` | 32 × 32 × 33 | 0.98× | 1.00× |
| `matmul` | 64 × 64 × 64 | 2.27× | 1.95× |
| `matmul` | 256 × 256 × 256 | 2.00× | 1.99× |

The floating-point extrema loop uses NEON `fminnm` and `fmaxnm`. LLVM
generates vector `fmul` and `fadd` for the shared matrix tiles. Shapes with
partial tiles, such as 33 output columns, use the general loop.

## Metal

On an Apple silicon Mac, build and benchmark with Accelerate as the CPU BLAS.
Override the list to measure other square matrix sizes.

```sh
make metal-bench METAL_BENCH_SIZES='128 512 1024 2048 4096'
```

The benchmark checks the matrix outputs against Accelerate before timing.
The matrix chain is `a.matmul(b).matmul(c)`. The Metal single and chain
columns include allocation, input copies and conversion of the final result
to a CPU NArray. The split chain also downloads and reuploads the
intermediate. The resident chain starts with GPU inputs and includes the
final readback. The table shows medians of five timed runs after two warm-ups.

Apple M2, macOS 27.3.1, Crystal 1.22.3, release build. All times are in milliseconds.

| Square size | CPU single | Metal single | CPU chain | Metal chain | Metal split chain | Metal resident chain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.007 | 0.255 | 0.012 | 0.251 | 0.486 | 0.209 |
| 512 | 0.194 | 0.669 | 0.392 | 0.888 | 1.328 | 0.710 |
| 1024 | 1.583 | 2.726 | 3.462 | 3.481 | 4.937 | 2.978 |
| 2048 | 13.858 | 10.741 | 28.010 | 17.422 | 21.368 | 14.118 |
| 4096 | 120.627 | 71.386 | 258.627 | 126.152 | 142.022 | 109.686 |

The reduction workload multiplies and adds scalars, squares the results and
sums them. Both Metal paths read back the final scalar. Times are in milliseconds.

| Elements | CPU | Metal with input copy | Metal with resident input |
| ---: | ---: | ---: | ---: |
| 1,048,576 | 2.356 | 1.276 | 0.948 |
| 4,194,304 | 9.407 | 4.395 | 3.082 |

## Initial measurements

The following speedups compare the SIMD changes through `9c3a45b` with
`e340309` on Linux x86-64, Ryzen 7 5700G, Crystal 1.22.3 and LLVM 22.1.3.
Both builds used the same `bench/simd.cr`, `--release`, the default compiler
target and no BLAS. Each number divides the baseline median time by the new
median time across five processes per build, pinned to one CPU and run in
alternating order. Checksums matched in every run. These are local observations,
not CI thresholds.

| Operation | Storage | Type | 16,384 elements | 262,144 elements |
|---|---|---|---:|---:|
| Scalar `gt` | GC | Float32 | 8.71× | 9.23× |
| Scalar `gt` | GC | Float64 | 4.53× | 4.46× |
| Array `eq` | Arena | Float64 | 2.76× | 2.38× |
| `minmax` | GC | Int32 | 1.99× | 1.92× |
| `minmax` | GC | UInt32 | 1.99× | 1.82× |
| `minmax` | GC | Float32 | 1.25× | 1.41× |
| `minmax` | GC | Float64 | 1.56× | 1.61× |
| `mulsum` | Arena | Float32 | 1.20× | 1.16× |
| `mulsum(axis: 0)` | Arena | Float32 | 11.21× | 16.55× |
| `mulsum(axis: 0)` | Arena | Float64 | 7.07× | 9.90× |
| `inner` | Arena | Float32 | 1.66× | 1.58× |
| Array division | Arena | Float32 | 1.46× | 1.20× |
| Array division | Arena | Float64 | 1.83× | 1.63× |
| Scalar division | Arena | Float32 | 1.87× | 1.93× |
| Row division | Arena | Float32 | 1.78× | 1.81× |
| In-place array division | Arena | Float32 | 2.09× | 1.84× |

The matrix product reductions here use 128 columns. They avoid a full-sized
product buffer and preserve the order of addition within each output. The
axis-zero loop processes independent columns together. The row division cases
broadcast a vector of 1,024 elements. GC timings for large output allocations
varied considerably, so the table uses arena rows for those operations.
In these historical runs, `copy` allocated the in-place target and broadcast
row on the GC heap even inside the arena. Current runs allocate both inputs
in the selected storage mode.

In separate trials, widening add, subtract and multiply to AVX2 did not
consistently improve both sizes. Division did, so only division received a
new AVX2 branch. The dispatch considers the contiguous run length, with a
minimum of 1,024 elements. The portable loops remain available on all targets.

To repeat the comparison, copy the same benchmark into both source trees.
The commands below also emit assembly and LLVM IR for inspection.

```sh
work=$(mktemp -d)
for rev in e340309 9c3a45b; do
  mkdir -p "$work/$rev/bench"
  git archive "$rev" src | tar -x -C "$work/$rev"
  git show 9c3a45b:bench/simd.cr > "$work/$rev/bench/simd.cr"
  (cd "$work/$rev" && crystal build --release --emit=asm,llvm-ir bench/simd.cr -o simd)
done
for i in 1 2 3 4 5; do
  order="e340309 9c3a45b"
  if [ $((i % 2)) -eq 0 ]; then order="9c3a45b e340309"; fi
  for rev in $order; do
    "$work/$rev/simd" > "$work/$rev/run-$i.tsv"
  done
done
```

One build of this benchmark with assembly and IR emission took 24.4 seconds
before and 25.2 seconds after the changes. The executable grew from 2,331,136
to 2,387,280 bytes. Build time depends on compiler caches and machine load.
