METAL_BUILD := build/metal
METAL_LIBRARY := $(abspath $(METAL_BUILD)/libnarray_metal.a)

.PHONY: metal metal-test
metal: $(METAL_LIBRARY)

$(METAL_BUILD)/metal_source.inc: native/narray_kernels.metal Makefile
	mkdir -p $(METAL_BUILD)
	xxd -i < $< > $@.tmp
	mv $@.tmp $@

$(METAL_BUILD)/narray_metal.o: native/narray_metal.m $(METAL_BUILD)/metal_source.inc Makefile
	xcrun clang -O3 -fobjc-arc -Wall -Wextra -Werror -I$(METAL_BUILD) -c $< -o $@

$(METAL_LIBRARY): $(METAL_BUILD)/narray_metal.o
	xcrun libtool -static -o $@ $<

metal-test: metal
	crystal spec -D narray_metal --link-flags '$(METAL_LIBRARY)' spec/narray/metal_spec.cr
