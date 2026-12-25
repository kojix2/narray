require "../spec_helper"

describe "NArray binary I/O" do
  it "copies unaligned native bytes and preserves floating-point bit patterns" do
    values = [1.25, -0.0, 0x7ff8000000000001_u64.unsafe_as(Float64), Float64::INFINITY]
    reference = IO::Memory.new
    values.each { |value| reference.write_bytes(value) }
    expected = reference.to_slice

    padded = Bytes.new(expected.size + 2, 0xff_u8)
    unaligned = padded[1, expected.size]
    unaligned.copy_from(expected)
    decoded = NArray(Float64).from_binary(unaligned, [2, 2])
    decoded.shape.should eq([2, 2])
    decoded.to_binary.should eq(expected)

    unaligned.fill(0_u8)
    encoded = decoded.to_binary
    GC.collect
    encoded.should eq(expected)
    encoded.fill(0_u8)
    decoded.to_binary.should eq(expected)

    binary_string = String.new(expected)
    NArray(Float64).from_binary(binary_string, [2, 2]).to_binary.should eq(expected)
  end

  it "preserves explicit byte order and shared storage when importing in place" do
    bytes = Bytes[0x12, 0x34, 0xab, 0xcd]
    original = NArray(UInt16).zeros(2)
    shared = original.view
    expect_raises(ArgumentError, /shape/) { original.store_binary(bytes[0, 2]) }
    shared.data.should eq([0_u16, 0_u16])

    original.store_binary(bytes, format: IO::ByteFormat::BigEndian).should be(original)
    shared.data.should eq([0x1234_u16, 0xabcd_u16])
    shared.to_binary(format: IO::ByteFormat::BigEndian).should eq(bytes)
    shared.to_binary(format: IO::ByteFormat::LittleEndian).should eq(Bytes[0x34, 0x12, 0xcd, 0xab])
  end

  it "stores unaligned native bytes in shared storage after validating the size" do
    original = NArray(UInt32)[1, 2]
    shared = original.view
    expected = NArray(UInt32)[0x12345678_u32, UInt32::MAX].to_binary
    padded = Bytes.new(expected.size + 1)
    source = padded[1, expected.size]
    source.copy_from(expected)

    expect_raises(ArgumentError, /divisible/) { original.store_binary(source[0, source.size - 1]) }
    expect_raises(ArgumentError, /shape/) { original.store_binary(source[0, 4]) }
    shared.data.should eq([1_u32, 2_u32])

    original.store_binary(source).should be(original)
    source.fill(0_u8)
    shared.data.should eq([0x12345678_u32, UInt32::MAX])

    shared.store_binary(String.new(NArray(UInt32)[3, 4].to_binary))
    original.data.should eq([3_u32, 4_u32])
  end

  it "keeps medium binary outputs independent across chunk changes and collection" do
    source = NArray(UInt8).full([512 * 1024], 0xaa_u8)
    outputs = Array(Bytes).new(12) do |index|
      bytes = source.to_binary
      bytes[0] = index.to_u8
      bytes
    end
    suffix = outputs[1][16_384..]

    12.times { source.to_binary }
    GC.collect

    outputs.each_with_index do |bytes, index|
      bytes[0].should eq(index.to_u8)
      bytes[1].should eq(0xaa_u8)
      bytes[-1].should eq(0xaa_u8)
    end
    suffix[0] = 0x55_u8
    outputs[1][16_384].should eq(0x55_u8)
    outputs[2][16_384].should eq(0xaa_u8)
    source[16_384].should eq(0xaa_u8)

    imported = NArray(UInt8).from_binary(outputs[2])
    outputs[2][16_384] = 0x66_u8
    imported[16_384].should eq(0xaa_u8)
  end

  it "handles empty native buffers and 128-bit integers" do
    empty = NArray(Float32).from_binary(Bytes.empty, [2, 0])
    empty.shape.should eq([2, 0])
    empty.to_binary.should be_empty
    empty.store_binary(Bytes.empty).should be(empty)

    values = NArray(UInt128)[0, UInt128::MAX - 1]
    NArray(UInt128).from_binary(values.to_binary).should eq(values)
  end
end
