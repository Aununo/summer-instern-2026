"""C8 write adapter; imports the NPU compiler only when the fused path runs."""
_CALLS = 0
_TOKENS = 0


def nz_offset(slot, channel, heads, dimension, block_tokens):
    head, coordinate = divmod(channel, dimension)
    block, position = divmod(slot, block_tokens)
    return (((block * heads + head) * (dimension // 32) + coordinate // 32)
            * block_tokens + position) * 32 + coordinate % 32


def quantize_scatter(key, value, slots, key_cache, value_cache, k_inverse, k_offset,
                     v_inverse, v_offset, tokens):
    import torch
    import triton
    import triton.language as tl
    from c8_fused_kernel import quantize_scatter_nz

    assert key_cache.dtype == value_cache.dtype == torch.int8
    assert key_cache.shape == value_cache.shape and key_cache.ndim == 4
    blocks, block_tokens, heads, dimension = key_cache.shape
    channels = heads * dimension
    assert dimension % 32 == 0 and key_cache.is_contiguous() and value_cache.is_contiguous()
    assert 0 <= tokens <= min(key.shape[0], value.shape[0], slots.numel())
    assert key.dtype == value.dtype and key.dtype in (torch.bfloat16, torch.float32)
    assert slots.dtype in (torch.int32, torch.int64) and slots.is_contiguous()
    scales = (k_inverse, k_offset, v_inverse, v_offset)
    assert all(tensor.dtype == scales[0].dtype and tensor.numel() in (1, channels)
               and tensor.is_contiguous() for tensor in scales)
    assert scales[0].dtype in (torch.bfloat16, torch.float32)
    if not tokens:
        return
    key = key.view(key.shape[0], channels)
    value = value.view(value.shape[0], channels)
    assert key.stride(1) == value.stride(1) == 1
    compute = tl.bfloat16 if torch.promote_types(key.dtype, scales[0].dtype) == torch.bfloat16 else tl.float32
    quantize_scatter_nz[(tokens,)](
        key, value, slots, key_cache, value_cache, *scales,
        key.stride(0), value.stride(0), heads, dimension, block_tokens,
        blocks * block_tokens, *(tensor.numel() == 1 for tensor in scales),
        compute, triton.next_power_of_2(channels), enable_fp_fusion=False,
    )


def write_consumer_cache(implementation, layer, key, value, kv_cache, metadata):
    global _CALLS, _TOKENS
    if implementation.key_cache is None:
        implementation.key_cache, implementation.value_cache = kv_cache[0], kv_cache[1]
    quantize_scatter(key, value, metadata.slot_mapping, implementation.key_cache,
                     implementation.value_cache, layer._c8_k_inv_scale, layer._c8_k_offset,
                     layer._c8_v_inv_scale, layer._c8_v_offset, metadata.num_actual_tokens)
    _CALLS += 1
    _TOKENS += metadata.num_actual_tokens


def counters(reset=False):
    global _CALLS, _TOKENS
    result = dict(calls=_CALLS, tokens=_TOKENS)
    if reset:
        _CALLS = _TOKENS = 0
    return result


def self_test():
    for heads, dimension, block_tokens in ((1, 128, 128), (2, 128, 128), (2, 64, 32)):
        offsets = {nz_offset(slot, channel, heads, dimension, block_tokens)
                   for slot in range(2 * block_tokens) for channel in range(heads * dimension)}
        assert offsets == set(range(2 * block_tokens * heads * dimension))
        assert nz_offset(block_tokens, 0, heads, dimension, block_tokens) == block_tokens * heads * dimension
    assert [round(x) for x in (-2.5, -1.5, -.5, .5, 1.5, 2.5)] == [-2, -2, 0, 0, 2, 2]
    assert counters(True) == dict(calls=0, tokens=0)
    print('C8_FUSED_CPU_SELF_TEST_PASS=1')


if __name__ == '__main__':
    self_test()
