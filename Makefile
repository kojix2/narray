METAL_BUILD := build/metal
METAL_LIBRARY := $(METAL_BUILD)/libnarray_metal.a
METAL_LINK_FLAGS := "$(abspath $(METAL_LIBRARY))"
METAL_SOURCES := native/narray_kernels.metal native/narray_reductions.metal native/narray_ordering.metal \
	native/narray_manipulation.metal native/narray_linalg.metal native/narray_checked.metal
METAL_SPEC_FLAGS ?= --release
METAL_BENCH_SIZES ?=

.PHONY: metal metal-test metal-bench
metal: $(METAL_LIBRARY)

$(METAL_BUILD)/metal_source.inc: $(METAL_SOURCES) Makefile
	mkdir -p $(METAL_BUILD)
	cat $(METAL_SOURCES) > $(METAL_BUILD)/kernels.metal
	xxd -i < $(METAL_BUILD)/kernels.metal > $@.tmp
	mv $@.tmp $@

$(METAL_BUILD)/narray_metal.o: native/narray_metal.m $(METAL_BUILD)/metal_source.inc Makefile
	xcrun clang -O3 -fobjc-arc -Wall -Wextra -Werror -I$(METAL_BUILD) -c $< -o $@

$(METAL_LIBRARY): $(METAL_BUILD)/narray_metal.o
	xcrun libtool -static -o $@ $<

metal-test: metal
	crystal spec $(METAL_SPEC_FLAGS) -D narray_metal --link-flags '$(METAL_LINK_FLAGS)' spec/narray/metal_spec.cr

metal-bench: metal
	crystal run --release -D narray_metal -D narray_blas --link-flags '$(METAL_LINK_FLAGS) -framework Accelerate' bench/metal.cr -- $(METAL_BENCH_SIZES)
