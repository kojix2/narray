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
