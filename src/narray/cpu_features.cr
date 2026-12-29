class NArray(T)
  # This switch controls NArray's own kernels. LLVM may still vectorize portable loops.
  {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:narray_disable_neon) %}
    private USE_NEON_KERNELS = true
  {% else %}
    private USE_NEON_KERNELS = false
  {% end %}

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    private module CpuFeatures
      private def self.cpuid(leaf : UInt32) : Tuple(UInt32, UInt32, UInt32)
        eax = ebx = ecx = edx = 0_u32
        asm("cpuid" : "={eax}"(eax), "={ebx}"(ebx), "={ecx}"(ecx), "={edx}"(edx)
                    : "{eax}"(leaf), "{ecx}"(0_u32)
                    :
                    : "volatile")
        {eax, ebx, ecx}
      end

      private def self.avx2_available? : Bool
        return false if cpuid(0_u32)[0] < 7
        # CPUID.1:ECX bits 27 and 28 indicate OSXSAVE and AVX.
        avx_state = (1_u32 << 27) | (1_u32 << 28)
        return false unless (cpuid(1_u32)[2] & avx_state) == avx_state

        xcr0_low = xcr0_high = 0_u32
        asm("xgetbv" : "={eax}"(xcr0_low), "={edx}"(xcr0_high)
                     : "{ecx}"(0_u32)
                     :
                     : "volatile")
        # XCR0 bits 1 and 2 enable the SSE and AVX register state.
        (xcr0_low & 6_u32) == 6_u32 && (cpuid(7_u32)[1] & (1_u32 << 5)) != 0
      end

      AVX2 = !{{ flag?(:narray_disable_avx2) }} && avx2_available?

      private def self.l1_data_cache_size : Int64
        if cpuid(0x80000000_u32)[0] >= 0x80000005_u32
          # AMD extended cache information reports L1D capacity in KiB.
          kib = cpuid(0x80000005_u32)[2] >> 24
          return kib.to_i64 * 1024 if kib > 0
        end

        return 0_i64 if cpuid(0_u32)[0] < 4
        eax, ebx, ecx = cpuid(4_u32)
        return 0_i64 unless (eax & 31) == 1 && ((eax >> 5) & 7) == 1

        # Deterministic cache parameters: line size, partitions, ways and sets.
        line_size = (ebx & 0xfff) + 1
        partitions = ((ebx >> 12) & 0x3ff) + 1
        ways = (ebx >> 22) + 1
        line_size.to_i64 * partitions * ways * (ecx.to_i64 + 1)
      end

      L1_DATA_CACHE_SIZE = l1_data_cache_size
    end
  {% end %}
end
