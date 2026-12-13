"""Static C8 quantization and direct NZ cache writes in one NPU kernel."""
import triton
import triton.language as tl


@triton.jit
def _quantize(value, inverse, offset, COMPUTE: tl.constexpr):
    # Match the two eager dtype-rounding boundaries and ties-to-even round().
    scaled = (value.to(tl.float32) * inverse.to(tl.float32)).to(COMPUTE).to(tl.float32)
    shifted = (scaled + offset.to(tl.float32)).to(COMPUTE).to(tl.float32)
    shifted = tl.where(shifted == shifted, shifted, 0.0)
    shifted = tl.minimum(tl.maximum(shifted, -128.0), 127.0)
    lower = tl.floor(shifted)
    fraction = shifted - lower
    odd = (lower.to(tl.int32) & 1) != 0
    return (lower + ((fraction > 0.5) | ((fraction == 0.5) & odd))).to(tl.int8)


@triton.jit
def quantize_scatter_nz(
    KEY, VALUE, SLOTS, KEY_CACHE, VALUE_CACHE, K_INV, K_OFFSET, V_INV, V_OFFSET,
    KEY_STRIDE: tl.constexpr, VALUE_STRIDE: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK_TOKENS: tl.constexpr,
    CACHE_TOKENS: tl.constexpr, K_INV_SCALAR: tl.constexpr, K_OFFSET_SCALAR: tl.constexpr,
    V_INV_SCALAR: tl.constexpr, V_OFFSET_SCALAR: tl.constexpr,
    COMPUTE: tl.constexpr, WIDTH: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.arange(0, WIDTH)
    active = channel < HEADS * DIM
    slot = tl.load(SLOTS + token).to(tl.int64)
    valid = active & (slot >= 0) & (slot < CACHE_TOKENS)
    head = channel // DIM
    dimension = channel % DIM
    destination = (((slot // BLOCK_TOKENS * HEADS + head) * (DIM // 32)
                    + dimension // 32) * BLOCK_TOKENS + slot % BLOCK_TOKENS) * 32 + dimension % 32
    key = tl.load(KEY + token * KEY_STRIDE + channel, mask=active, other=0)
    value = tl.load(VALUE + token * VALUE_STRIDE + channel, mask=active, other=0)
    k_inv = tl.load(K_INV + (channel * 0 if K_INV_SCALAR else channel), mask=active, other=0)
    k_offset = tl.load(K_OFFSET + (channel * 0 if K_OFFSET_SCALAR else channel), mask=active, other=0)
    v_inv = tl.load(V_INV + (channel * 0 if V_INV_SCALAR else channel), mask=active, other=0)
    v_offset = tl.load(V_OFFSET + (channel * 0 if V_OFFSET_SCALAR else channel), mask=active, other=0)
    tl.store(KEY_CACHE + destination, _quantize(key, k_inv, k_offset, COMPUTE), mask=valid)
    tl.store(VALUE_CACHE + destination, _quantize(value, v_inv, v_offset, COMPUTE), mask=valid)
