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

  it "handles empty native buffers and 128-bit integers" do
    empty = NArray(Float32).from_binary(Bytes.empty, [2, 0])
    empty.shape.should eq([2, 0])
    empty.to_binary.should be_empty

    values = NArray(UInt128)[0, UInt128::MAX - 1]
    NArray(UInt128).from_binary(values.to_binary).should eq(values)
  end
end
