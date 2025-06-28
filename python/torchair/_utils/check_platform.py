def is_support_91095():
    try:
        import torch_npu
        is_91095 = "Ascend910_95" in torch_npu.npu.get_device_name()
    except (ImportError) as e:
        is_91095 = False
    return is_91095