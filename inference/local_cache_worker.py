"""Install consumer offload fixes before model/connector initialization."""
from vllm_ascend.worker.worker import NPUWorker


class LocalCacheWorker(NPUWorker):
    def init_device(self):
        from local_cache import install
        install()
        super().init_device()
