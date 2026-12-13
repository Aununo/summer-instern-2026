"""vLLM worker extension: switch local H2D without reallocating the KV pools."""
import os


class BackendSwitch:
    def set_copy_backend(self, mode, slice_bytes=0):
        if mode not in {'async', 'batch', 'aiv'}:
            raise ValueError('Invalid copy backend')
        if slice_bytes not in {0, 8192, 16384}:
            raise ValueError('Copy slice bytes must be 0, 8192 or 16384')
        cap = int(os.getenv('MC_ASCEND_AIV_MAX_BYTES_PER_LAUNCH', '131072'))
        blocks = int(os.getenv('MC_ASCEND_AIV_BLOCK_DIM', '48'))
        os.environ.pop('MC_ASCEND_LOCAL_COPY_FORCE_ASYNC', None)
        os.environ.pop('MC_ASCEND_LOCAL_COPY_FORCE_SYNC', None)
        os.environ['MC_ASCEND_HYBRID_AIV'] = '1' if mode == 'aiv' else '0'
        os.environ['MC_ASCEND_COPY_SLICE_BYTES'] = str(slice_bytes)
        if mode == 'async':
            os.environ['MC_ASCEND_LOCAL_COPY_FORCE_ASYNC'] = '1'
        result = dict(rank=self.local_rank, mode=mode, launch_cap_bytes=cap, block_dim=blocks,
                      copy_slice_bytes=slice_bytes)
        print('INFERENCE_COPY_BACKEND=' + str(result), flush=True)
        return result


if __name__ == '__main__':
    original = dict(os.environ)
    worker = BackendSwitch()
    worker.local_rank = 0
    try:
        os.environ['MC_ASCEND_LOCAL_COPY_FORCE_SYNC'] = '1'
        worker.set_copy_backend('async')
        assert os.environ['MC_ASCEND_LOCAL_COPY_FORCE_ASYNC'] == '1'
        assert 'MC_ASCEND_LOCAL_COPY_FORCE_SYNC' not in os.environ
        worker.set_copy_backend('batch')
        assert 'MC_ASCEND_LOCAL_COPY_FORCE_ASYNC' not in os.environ
        assert os.environ['MC_ASCEND_HYBRID_AIV'] == '0'
        worker.set_copy_backend('aiv')
        assert os.environ['MC_ASCEND_HYBRID_AIV'] == '1'
        worker.set_copy_backend('aiv', 8192)
        assert os.environ['MC_ASCEND_COPY_SLICE_BYTES'] == '8192'
        before = dict(os.environ)
        try:
            worker.set_copy_backend('batch', 1)
        except ValueError:
            pass
        else:
            raise AssertionError('Unaligned fragments were accepted')
        assert dict(os.environ) == before
        before = dict(os.environ)
        try:
            worker.set_copy_backend('unknown')
        except ValueError:
            pass
        else:
            raise AssertionError('Unknown backend was accepted')
        assert dict(os.environ) == before
    finally:
        os.environ.clear()
        os.environ.update(original)
    print('BACKEND_SWITCH_SELF_TEST_PASS=1')
