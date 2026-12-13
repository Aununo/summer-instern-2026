"""Matched bulk and layer-wise reads of the same native Qwen3 C8 pages."""
import hashlib

from repair_switch import RepairSwitch


class BulkControl(RepairSwitch):
    def set_detailed_trace(self, enabled):
        import os

        assert type(enabled) is bool
        # The pinned transport tests presence of MC_ASCEND_LOCAL_COPY_TRACE.
        for name in ('MC_ASCEND_LOCAL_COPY_TRACE', 'VLLM_ASCEND_LAYERWISE_TRACE'):
            if enabled:
                os.environ[name] = '1'
            else:
                os.environ.pop(name, None)
        os.environ.pop('MC_ASCEND_LOCAL_COPY_DETAIL_TRACE', None)
        return dict(rank=self.local_rank, detailed_trace=enabled,
                    mooncake_trace='MC_ASCEND_LOCAL_COPY_TRACE' in os.environ,
                    layer_trace=os.getenv('VLLM_ASCEND_LAYERWISE_TRACE') == '1')

    def prepare_bulk_prefix(self, blocks):
        import torch
        import local_cache
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import (
            LayerPoolKey, PoolKey,
        )

        pool = local_cache._pool
        assert pool.use_layerwise and not pool.load_async and pool.num_layers == 64
        assert pool.tp_size == 8 and pool.pp_size == 1 and pool.put_step == 1
        assert blocks in (30, 54)
        assert pool.m_store.cleanup_executor is None and len(local_cache._saved) == blocks * 64
        tensors = [t for pair in pool.kv_caches.values() for t in pair]
        assert len(tensors) == 128
        assert all(t.is_contiguous() and t.dtype == torch.int8 and t[0].numel() == 16384 for t in tensors)
        self._page_at = {t.data_ptr() + i * 16384: (t, i) for t in tensors for i in range(len(t))}
        self._bulk_layer_keys = {}
        self._expected_pages = {}
        for name, pieces in local_cache._saved.items():
            _, chunk_hash, layer = name.rsplit('@', 2)
            layer = int(layer)
            assert name == LayerPoolKey(pool.metadata, chunk_hash, layer).to_string()
            assert 0 <= layer < 64 and len(pieces) == 2
            bulk_key = PoolKey(pool.metadata, chunk_hash).to_string()
            by_layer = self._bulk_layer_keys.setdefault(bulk_key, [None] * 64)
            assert by_layer[layer] is None
            by_layer[layer] = name
            self._expected_pages[name] = self._hash_kv(pieces)

        keys = list(self._bulk_layer_keys)
        assert len(keys) == blocks and all(all(row) for row in self._bulk_layer_keys.values())
        assert not any(pool.m_store.exists(keys))
        addresses, sizes = [], []
        for key in keys:
            pieces = [piece for name in self._bulk_layer_keys[key] for piece in local_cache._saved[name]]
            assert len(pieces) == 128
            addresses.append([addr for addr, size in pieces])
            sizes.append([size for addr, size in pieces])
        # Preserve the exact K/V order used by the native all-layer prepare_value().
        for row in addresses:
            offsets = {p - base for p, base in zip(row, pool.kv_caches_base_addr, strict=True)}
            assert len(offsets) == 1
        pool.m_store.put(keys, addresses, sizes)
        assert list(pool.m_store.exists(keys)) == [1] * blocks
        local_cache.configure(True, verify_bytes=False)
        local_cache.configure(False)
        self._bulk = False
        native_load = pool.start_load_kv
        native_lookup = pool.lookup_scheduler
        self._native_get = pool.m_store.get

        def load(metadata):
            # Store publication and vLLM block release keep their original bookkeeping.
            pool.use_layerwise = not self._bulk
            try:
                native_load(metadata)
            finally:
                pool.use_layerwise = True

        def lookup(token_len, hashes, use_layerwise):
            return native_lookup(token_len, hashes, not self._bulk)

        # The installed layer retriever iterates token_len_chunk (scheduled prompt).
        # Limit it to the hit length already computed by native start_load_kv.
        import copy
        native_retrieve = pool.retrieve_layer
        def retrieve(request):
            if request.token_len_chunk != request.load_spec.token_len:
                request = copy.copy(request)
                request.token_len_chunk = request.load_spec.token_len
            return native_retrieve(request)
        pool.retrieve_layer = retrieve
        pool.start_load_kv = load
        pool.lookup_scheduler = lookup
        digest = hashlib.sha256(b''.join(self._expected_pages[k] for k in sorted(self._expected_pages)))
        return dict(rank=self.local_rank, bulk_keys=len(keys), layer_keys=len(self._expected_pages),
                    int8_bytes=sum(map(sum, sizes)), kv_sha256=digest.hexdigest())

    def _hash_kv(self, pieces):
        digest = hashlib.sha256()
        for address, size in pieces:
            assert size == 16384
            tensor, block = self._page_at[address]
            digest.update(tensor[block].cpu().numpy().tobytes())
        return digest.digest()

    def set_prefix_load(self, layout, verify_pages=False):
        import local_cache
        assert layout in ('bulk', 'layerwise') and type(verify_pages) is bool
        self._bulk = layout == 'bulk'
        self._checked_keys = set()
        store = local_cache._pool.m_store
        store.get = self._native_get
        if verify_pages:
            def checked_get(keys, addresses, sizes):
                self._native_get(keys, addresses, sizes)
                for key, row, lengths in zip(keys, addresses, sizes):
                    names = self._bulk_layer_keys[key] if self._bulk else [key]
                    assert len(row) == len(lengths) == 2 * len(names)
                    for i, name in enumerate(names):
                        pieces = zip(row[2*i:2*i+2], lengths[2*i:2*i+2])
                        assert self._hash_kv(pieces) == self._expected_pages[name], name
                        assert name not in self._checked_keys
                        self._checked_keys.add(name)
            store.get = checked_get
        state = local_cache.configure(False, poison=True)
        assert state['poisoned_bytes'] >= 60 * 1024**2
        return dict(rank=self.local_rank, layout=layout, poisoned_bytes=state['poisoned_bytes'])

    def checked_prefix_bytes(self, blocks):
        assert self._checked_keys <= self._expected_pages.keys() and len(self._checked_keys) == blocks * 64
        assert all(len(self._checked_keys.intersection(keys)) in (0, 64) for keys in self._bulk_layer_keys.values())
        return dict(rank=self.local_rank, checked_bytes=len(self._checked_keys) * 2 * 16384)
