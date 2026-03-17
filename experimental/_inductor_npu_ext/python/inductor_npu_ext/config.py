import os

# Gen device sync before and after each fused kernel execution
_sync_around_fuse_kernel = os.getenv("ASCEND_LAUNCH_BLOCKING", None) == "1"

_debugging_host_only = False

# Enable submitting fused kernels to torch_npu TaskQueue instead of launching
# them synchronously from the calling thread.
_enable_taskqueue = os.getenv("INDUCTOR_NPU_EXT_ENABLE_TASKQUEUE", "0") == "1"
