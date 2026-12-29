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
