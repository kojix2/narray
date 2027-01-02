METAL_BUILD := build/metal
METAL_LIBRARY := $(abspath $(METAL_BUILD)/libnarray_metal.a)
METAL_SOURCES := native/narray_kernels.metal native/narray_reductions.metal native/narray_ordering.metal \
	native/narray_manipulation.metal native/narray_linalg.metal native/narray_checked.metal

.PHONY: metal metal-test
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
	crystal spec -D narray_metal --link-flags '$(METAL_LIBRARY)' spec/narray/metal_spec.cr
