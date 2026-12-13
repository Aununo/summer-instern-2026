"""Worker RPC switches for controlled C8 and local-copy repair experiments."""
import inspect
import os
import re
import textwrap
import __future__
from pathlib import Path

from backend_switch import BackendSwitch


def patched_forward(source):
    first = 'key, value = self._quantize_kv_to_int8(key, value, layer, attn_metadata.num_actual_tokens)'
    second = 'query, key, value, _ = self.reshape_and_cache(query, key, value, kv_cache, attn_metadata, output)'
    pattern = re.compile(r'(?m)^( +)' + re.escape(first) + r'\n\1' + re.escape(second) + r'$')
    assert len(pattern.findall(source)) == 2, 'C8 forward changed; inspect before applying the repair'
    return pattern.sub(lambda match: match[1] + 'write_consumer_cache(self, layer, key, value, kv_cache, attn_metadata)', source)


class RepairSwitch(BackendSwitch):
    def set_local_cache_export(self, enabled, poison=False, verify_bytes=False):
        assert os.getenv('INFERENCE_SINGLE_MODEL') == '1'
        from local_cache import configure
        return dict(rank=self.local_rank, **configure(enabled, poison, verify_bytes))

    def enable_replay_counter(self):
        if os.getenv('ENFORCE_EAGER', '1') == '0':
            from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
            if not hasattr(ACLGraphWrapper, '_repair_replays'):
                original = ACLGraphWrapper.__call__
                assert not original.__code__.co_freevars
                source = inspect.getsource(original)
                needle = '        entry.aclgraph.replay()'
                assert source.count(needle) == 1
                source = source.replace(needle, '        ACLGraphWrapper._repair_replays += 1\n'+needle)
                namespace = dict(original.__globals__)
                exec(compile(textwrap.dedent(source), '<count-graph-replays>', 'exec',
                             flags=__future__.annotations.compiler_flag), namespace)
                ACLGraphWrapper.__call__ = namespace['__call__']
                ACLGraphWrapper._repair_replays = 0
        return dict(rank=self.local_rank)

    def get_repair_counters(self, reset=False):
        from c8_fused import counters
        graph = dict(mode=self.vllm_config.compilation_config.cudagraph_mode.name, captured=0, replays=0)
        if os.getenv('ENFORCE_EAGER', '1') == '0':
            from vllm.compilation.counter import compilation_counter
            from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
            graph.update(captured=compilation_counter.num_cudagraph_captured,
                         replays=ACLGraphWrapper._repair_replays)
            if reset:
                ACLGraphWrapper._repair_replays = 0
        names = {'ascend_transport.so', 'libmooncake_aiv_bridge.so',
                 'libaiv_direct_cpu_kernel.so', 'libaiv_direct_cpu_dual_kernel.so',
                 'libaiv_scatter_kernel.so'}
        libraries = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                            if line.split()[-1].rsplit('/', 1)[-1] in names})
        return dict(rank=self.local_rank, libraries=libraries,
                    graph=graph, **counters(reset))

    def set_repair_mode(self, mode, fused_c8, block_dim=48, slice_bytes=0,
                        launch_cap_bytes=2097152, submessage_bytes=16384):
        if mode not in {'async', 'batch', 'aiv'} or type(fused_c8) is not bool:
            raise ValueError('Invalid repair mode')
        if block_dim not in (4, 8, 16, 24, 32, 40, 48) or slice_bytes not in (0, 8192, 16384):
            raise ValueError('Invalid AIV geometry')
        if launch_cap_bytes not in (65536, 131072, 524288, 2097152) or submessage_bytes not in (8192, 16384):
            raise ValueError('Invalid AIV launch configuration')
        from c8_fused import write_consumer_cache
        from vllm_ascend.attention.attention_v1 import AscendC8AttentionBackendImpl

        cls = AscendC8AttentionBackendImpl
        if not hasattr(cls, '_repair_original_forward'):
            cls._repair_original_forward = cls.forward
            source = patched_forward(inspect.getsource(cls.forward))
            namespace = dict(cls.forward.__globals__, write_consumer_cache=write_consumer_cache)
            exec(compile(textwrap.dedent(source), '<fused-c8-forward>', 'exec',
                         flags=__future__.annotations.compiler_flag), namespace)
            cls._repair_fused_forward = namespace['forward']
        cls.forward = cls._repair_fused_forward if fused_c8 else cls._repair_original_forward
        os.environ['MC_ASCEND_AIV_BLOCK_DIM'] = str(block_dim)
        os.environ['MC_ASCEND_AIV_MAX_BYTES_PER_LAUNCH'] = str(launch_cap_bytes)
        os.environ['MC_ASCEND_AIV_SUBMESSAGE_BYTES'] = str(submessage_bytes)
        import ctypes
        bridge = ctypes.CDLL(os.environ['MC_ASCEND_AIV_BRIDGE'])
        getter = bridge.mooncakeAivGetBlockDim
        getter.argtypes = [ctypes.c_uint64]
        getter.restype = ctypes.c_uint32
        assert getter(32768) == block_dim, 'AIV bridge did not apply the requested block dimension'
        result = self.set_copy_backend(mode, slice_bytes)
        result['fused_c8'] = fused_c8
        result['verified_block_dim'] = getter(32768)
        print('INFERENCE_REPAIR_MODE=' + str(result), flush=True)
        return result


if __name__ == '__main__':
    import ast
    sample = '''def forward(self):
            if True:
                key, value = self._quantize_kv_to_int8(key, value, layer, attn_metadata.num_actual_tokens)
                query, key, value, _ = self.reshape_and_cache(query, key, value, kv_cache, attn_metadata, output)
            else:
                if True:
                    key, value = self._quantize_kv_to_int8(key, value, layer, attn_metadata.num_actual_tokens)
                    query, key, value, _ = self.reshape_and_cache(query, key, value, kv_cache, attn_metadata, output)
'''
    result = patched_forward(sample)
    assert result.count('write_consumer_cache(') == 2
    ast.parse(result)
    try:
        patched_forward('def forward(self): pass')
    except AssertionError:
        pass
    else:
        raise AssertionError('Changed source accepted')
    print('REPAIR_SWITCH_SELF_TEST_PASS=1')
