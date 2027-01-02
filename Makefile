METAL_BUILD := build/metal
METAL_LIBRARY := $(abspath $(METAL_BUILD)/libnarray_metal.a)

.PHONY: metal metal-test
metal: $(METAL_LIBRARY)

$(METAL_BUILD)/narray_metal.o: native/narray_metal.m Makefile
	mkdir -p $(METAL_BUILD)
	xcrun clang -O3 -fobjc-arc -Wall -Wextra -Werror -c $< -o $@

$(METAL_LIBRARY): $(METAL_BUILD)/narray_metal.o
	xcrun libtool -static -o $@ $<

metal-test: metal
	crystal spec -D narray_metal --link-flags '$(METAL_LIBRARY)' spec/narray/metal_spec.cr
