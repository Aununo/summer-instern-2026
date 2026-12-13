"""One AIV launch per rank. Each attention layer waits for all participating AIVs."""
import ctypes as C
import os
from pathlib import Path

import numpy as np
import torch

from bulk_control import BulkControl


class OneWorker(BulkControl):

    def prepare_bulk_prefix(self, blocks):
        import local_cache
        seed = local_cache._saved.copy()
        record = super().prepare_bulk_prefix(blocks)
        pool = local_cache._pool
        assert blocks == 54
        keys = tuple(self._bulk_layer_keys)
        pages = [piece for layer in range(64) for key in keys
                 for piece in seed[self._bulk_layer_keys[key][layer]]]
        addresses, sizes = zip(*pages)
        name = keys[-1] + '@layer_first_prefix'
        pool.m_store.put([name], [list(addresses)], [list(sizes)])
        self._one_objects = {keys: name}
        self._source_address(name, blocks)

        bridge = C.CDLL(os.environ['MC_ASCEND_AIV_BRIDGE'])
        alloc = bridge.mooncakeAivAllocMappedHost
        alloc.argtypes = [C.c_size_t,C.c_size_t,C.POINTER(C.c_void_p),C.POINTER(C.c_void_p)]
        # The benchmark owns this one buffer for the lifetime of its worker.
        backing, mapped = C.c_void_p(), C.c_void_p()
        assert alloc(8192,4096,C.byref(backing),C.byref(mapped)) == 0
        self._metadata_owner = backing
        self._baseptr = mapped.value
        self._idptr = self._baseptr + 1024
        self._progress = self._baseptr + 4096
        self._cores = 48
        self._ids = np.ctypeslib.as_array((C.c_uint32 * 128).from_address(self._idptr))
        tensors = [t for pair in pool.kv_caches.values() for t in pair]
        assert len(tensors)==128 and len(set(t.shape[0] for t in tensors))==1
        self._block_count = tensors[0].shape[0]
        bases = np.ctypeslib.as_array((C.c_uint64 * 128).from_address(self._baseptr))
        bases[:] = pool.kv_caches_base_addr
        assert all(t.data_ptr()==base for t,base in zip(tensors,bases))
        self._kernel_library = C.CDLL(str(Path(os.environ['ONE_AIV_BUILD'])/'lib/liblayer_kernel.so'), mode=C.RTLD_GLOBAL)
        lib = C.CDLL(str(Path(os.environ['ONE_AIV_BUILD'])/'liblayer_bridge.so'))
        self._launch = lib.launch_layers
        self._launch.argtypes = [C.c_void_p]*4+[C.c_uint32,C.c_uint32,C.c_void_p]
        self._wait = lib.wait_layers
        self._wait.argtypes = [C.c_void_p,C.c_uint32,C.c_uint32]
        self._one_stream = torch.npu.Stream()
        self._active = False
        self._one = False
        original = pool.retrieve_layer

        def retrieve(request):
            if self._one:
                return self._retrieve_one(request)
            return original(request)

        pool.retrieve_layer = retrieve
        return record

    def _source_address(self, name, blocks):
        import local_cache
        store = local_cache._pool.m_store
        replicas = store.store.get_replica_desc(name)
        assert len(replicas)==1 and replicas[0].is_memory_replica()
        replica = replicas[0].get_memory_descriptor().buffer_descriptor
        assert replica.transport_endpoint == store.local_seg, (replica.transport_endpoint,store.local_seg)
        assert replica.size == blocks*2*1024**2 and replica.buffer_address % 64 == 0
        return replica.buffer_address

    def set_prefix_load(self, layout, verify_pages=False):
        self._one = layout == 'one'
        self._verify = verify_pages
        self._submissions = 0
        self._layer_zero = None
        self._gates = 0
        return super().set_prefix_load('layerwise' if self._one else layout, verify_pages)

    def one_counts(self):
        return dict(rank=self.local_rank, launches=self._submissions,
                    gates=self._gates, ready_at_first_gate=self._layer_zero)

    def _retrieve_one(self, request):
        import local_cache
        pool = local_cache._pool
        length = request.load_spec.token_len
        assert length % 128 == 0 and request.load_spec.vllm_cached_tokens == 0
        records = list(pool.token_database.process_tokens(length,request.block_hashes,0))
        keys = tuple(k.to_string() for _,_,k in records)
        blocks = len(keys)
        assert blocks * 128 == length and blocks <= len(self._ids)
        ids = [request.block_ids[start//128] for start,_,_ in records]
        assert len(set(ids))==blocks and min(ids)>=0 and max(ids)<self._block_count
        assert not self._active
        source = self._source_address(self._one_objects[keys],blocks)
        self._ids[:blocks] = ids
        C.memset(self._progress,0,self._cores*64)
        rc = self._launch(source,self._baseptr,self._idptr,self._progress,blocks,
                          self._cores,self._one_stream.npu_stream)
        if rc:
            raise RuntimeError(f'load_kv_layers launch failed: {rc}')
        self._active = True
        self._submissions += 1
        yield None
        for layer in range(64):
            ready = self._wait(self._progress,self._cores,layer+1)
            if ready < layer+1:
                raise RuntimeError(f'layer {layer} timed out on rank {self.local_rank}')
            self._gates += 1
            if layer == 0:
                self._layer_zero = ready
            if self._verify:
                for (start,end,_),key in zip(records,keys):
                    addr,size = pool.token_database.prepare_value_layer(start,end,request.block_ids,layer)
                    name = self._bulk_layer_keys[key][layer]
                    assert self._hash_kv(zip(addr,size)) == self._expected_pages[name]
                    self._checked_keys.add(name)
            if layer == 63:
                self._one_stream.synchronize()
                self._active = False
                yield torch.ones(length,dtype=torch.bool,device='cpu')
            else:
                yield None
