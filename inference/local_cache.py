"""Enable raw INT8 CPU offload on one consumer, preserving the Store path."""
import __future__
import inspect
import textwrap
import hashlib


_pool = None
_export = False
_puts = 0
_put_bytes = 0
_verify_bytes = False
_saved = {}
_last_keys = set()
_loaded = {}
_hashes = {}


def patched_source(source, kind):
    old = ('if self.kv_role in ["kv_producer", "kv_both"]:' if kind == 'register'
           else 'if self.kv_role == "kv_consumer":')
    assert source.count(old) == 1, f'Inspect changed layerwise {kind} implementation'
    new = (old[:-1] + ' or self.consumer_is_to_put:' if kind == 'register'
           else 'if self.kv_role == "kv_consumer" and not self.consumer_is_to_put:')
    return source.replace(old, new)


def replace_method(method, kind):
    assert not method.__code__.co_freevars
    namespace = dict(method.__globals__)
    exec(compile(textwrap.dedent(patched_source(inspect.getsource(method), kind)),
                 '<local-int8-cache>', 'exec', flags=__future__.annotations.compiler_flag), namespace)
    return namespace[method.__name__]


def finish_skipped(pool, metadata):
    pool.current_layer += 1
    if pool.current_layer == pool.num_layers:
        for request in metadata.requests:
            if request.can_save and request.is_last_chunk:
                pool.kv_send_thread.set_finished_request(request.req_id)


def install():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend

    initialize = KVPoolWorker.__init__
    register = replace_method(KVPoolWorker.register_kv_caches, 'register')
    save = replace_method(AscendStoreConnector.save_kv_layer, 'save')
    put = MooncakeBackend.put
    get = MooncakeBackend.get

    def initialize_local(self, *args, **kwargs):
        global _pool
        initialize(self, *args, **kwargs)
        assert self.kv_role == 'kv_consumer' and self.consumer_is_to_put
        assert not self.enable_c8_store_quant, 'Already quantized INT8 must not be quantized again'
        _pool = self

    def save_local(self, *args, **kwargs):
        if _export:
            return save(self, *args, **kwargs)
        finish_skipped(self.connector_worker, self._get_connector_metadata())

    def put_local(self, keys, addresses, sizes):
        global _puts, _put_bytes
        result = put(self, keys, addresses, sizes)
        _puts += 1
        _put_bytes += sum(sum(row) for row in sizes)
        if _verify_bytes:
            _last_keys.add(keys[-1])
            _saved.update((key, tuple(zip(addresses[i], sizes[i]))) for i, key in enumerate(keys))
        return result

    def get_local(self, keys, addresses, sizes):
        result = get(self, keys, addresses, sizes)
        if _verify_bytes:
            _loaded.update((key, tuple(zip(addresses[i], sizes[i]))) for i, key in enumerate(keys))
        return result

    KVPoolWorker.__init__ = initialize_local
    KVPoolWorker.register_kv_caches = register
    AscendStoreConnector.save_kv_layer = save_local
    MooncakeBackend.put = put_local
    MooncakeBackend.get = get_local


def hash_block(pieces):
    tensors = [tensor for pair in _pool.kv_caches.values() for tensor in pair]
    digest = hashlib.sha256()
    total = 0
    for address, size in pieces:
        matches = [t for t in tensors if t.data_ptr() <= address < t.data_ptr() + t.numel()]
        assert len(matches) == 1
        tensor = matches[0]
        block_bytes = tensor[0].numel()
        offset = address - tensor.data_ptr()
        assert offset % block_bytes == 0 and size == block_bytes
        data = tensor[offset // block_bytes].cpu().numpy().tobytes()
        assert len(data) == size
        digest.update(data)
        total += size
    return digest.hexdigest(), total


def configure(enabled, poison=False, verify_bytes=False):
    global _export, _puts, _put_bytes, _verify_bytes
    if any(type(v) is not bool for v in (enabled, poison, verify_bytes)) or (enabled and poison):
        raise ValueError('Invalid cache export/poison transition')
    assert _pool is not None
    if enabled:
        _puts = _put_bytes = 0
        _verify_bytes = verify_bytes
        _saved.clear()
        _last_keys.clear()
        _loaded.clear()
        _hashes.clear()
    _export = enabled
    poisoned = 0
    if poison:
        import torch
        tensors = [tensor for pair in _pool.kv_caches.values() for tensor in pair]
        assert len(tensors) == 2 * _pool.num_layers
        assert all(t.dtype == torch.int8 and t.is_contiguous() for t in tensors)
        if _verify_bytes:
            # The final block contains the recomputed prompt token; compare unchanged blocks.
            _hashes.update((key, hash_block(pieces)) for key, pieces in _saved.items()
                           if key not in _last_keys)
            assert _hashes
        for tensor in tensors:
            tensor.fill_(85)
            poisoned += tensor.numel()
        torch.npu.synchronize()
    checked = 0
    if _verify_bytes and not enabled and not poison:
        assert _hashes.keys() <= _loaded.keys()
        for key, expected in _hashes.items():
            assert hash_block(_loaded[key]) == expected, f'Raw INT8 KV roundtrip mismatch: {key}'
            checked += expected[1]
    return dict(export_enabled=_export, put_calls=_puts, put_bytes=_put_bytes,
                poisoned_bytes=poisoned, verified_bytes=checked, layers=_pool.num_layers)


if __name__ == '__main__':
    import ast
    from types import SimpleNamespace
    for kind, source in [('register', 'def register(self):\n    if self.kv_role in ["kv_producer", "kv_both"]:\n        pass\n'),
                         ('save', 'def save(self):\n    if self.kv_role == "kv_consumer":\n        return\n')]:
        ast.parse(patched_source(source, kind))
        try:
            patched_source('changed source', kind)
        except AssertionError:
            pass
        else:
            raise AssertionError('Changed upstream source accepted')
    finished = []
    pool = SimpleNamespace(current_layer=0, num_layers=2,
                           kv_send_thread=SimpleNamespace(set_finished_request=finished.append))
    metadata = SimpleNamespace(requests=[SimpleNamespace(can_save=True, is_last_chunk=True, req_id='yes'),
                                         SimpleNamespace(can_save=False, is_last_chunk=True, req_id='no')])
    finish_skipped(pool, metadata)
    assert not finished
    finish_skipped(pool, metadata)
    assert finished == ['yes']
    class BytesTensor:
        def __init__(self, base, data):
            self.base, self.data = base, data
        def data_ptr(self):
            return self.base
        def numel(self):
            return len(self.data)
        def __getitem__(self, block):
            return BytesTensor(self.base + block * 4, self.data[block*4:block*4+4])
        def cpu(self):
            return self
        def numpy(self):
            return self
        def tobytes(self):
            return self.data
    _pool = SimpleNamespace(kv_caches={'layer0': (BytesTensor(1000, b'abcdefgh'),
                                               BytesTensor(2000, b'WXYZ1234'))})
    assert hash_block([(1004, 4), (2000, 4)]) == (hashlib.sha256(b'efghWXYZ').hexdigest(), 8)
    try:
        hash_block([(1001, 4)])
    except AssertionError:
        pass
    else:
        raise AssertionError('Unaligned source block accepted')
    try:
        configure(True, True)
    except ValueError:
        pass
    else:
        raise AssertionError('Poisoning during export accepted')
    print('LOCAL_CACHE_SELF_TEST_PASS=1')
