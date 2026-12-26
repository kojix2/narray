class NArray(T)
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

      AVX2 = avx2_available?
    end
  {% end %}
end
