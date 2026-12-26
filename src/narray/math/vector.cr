{% if flag?(:linux) && flag?(:x86_64) && flag?(:gnu) && !flag?(:static) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
  require "c/dlfcn"

  class NArray(T)
    module Math
      private module VectorMath
        HANDLE = CpuFeatures::AVX2 ? LibC.dlopen("libmvec.so.1", LibC::RTLD_NOW | LibC::RTLD_LOCAL) : Pointer(Void).null

        private def self.resolve(name)
          HANDLE.null? ? Pointer(Void).null : LibC.dlsym(HANDLE, name)
        end

        EXP_F32 = resolve("_ZGVdN8v_expf")
        EXP_F64 = resolve("_ZGVdN4v_exp")
        SIN_F32 = resolve("_ZGVdN8v_sinf")
        SIN_F64 = resolve("_ZGVdN4v_sin")

        def self.apply(kernel : Void*, output : U*, input : U*, count : Int32) : Nil forall U
          width = 32 // sizeof(U)
          vectors, tail = count.divmod(width)
          apply_vectors(output.as(Void*), input.as(Void*), vectors, kernel) if vectors > 0
          if tail > 0
            # Pad the tail so the same vector routine handles every value.
            offset = vectors * width
            scratch = StaticArray(U, 8).new(U.zero)
            scratch.to_unsafe.copy_from(input + offset, tail)
            apply_vectors(scratch.to_unsafe.as(Void*), scratch.to_unsafe.as(Void*), 1, kernel)
            (output + offset).copy_from(scratch.to_unsafe, tail)
          end
        end

        # The GNU vector function ABI takes and returns one 256-bit argument in
        # ymm0. The bridge keeps the pointers and vector count across libmvec calls.
        @[NoInline]
        @[Naked]
        private def self.apply_vectors(output : Void*, input : Void*, vectors : Int32, kernel : Void*) : Nil
          asm("pushq %r12
               pushq %r13
               pushq %r14
               pushq %r15
               subq $$8, %rsp
               movq %rdi, %r12
               movq %rsi, %r13
               movl %edx, %r14d
               movq %rcx, %r15
               1:
               vmovups (%r13), %ymm0
               call *%r15
               vmovups %ymm0, (%r12)
               addq $$32, %r13
               addq $$32, %r12
               decl %r14d
               jnz 1b
               vzeroupper
               addq $$8, %rsp
               popq %r15
               popq %r14
               popq %r13
               popq %r12
               retq" : : : : "volatile")
        end
      end
    end
  end
{% end %}
