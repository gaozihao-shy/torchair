def is_arch35():
    try:
        import torch_npu
        is_arch35 = "Ascend910_95" in torch_npu.npu.get_device_name()
    except (ImportError) as e:
        is_arch35 = false
    return is_arch35