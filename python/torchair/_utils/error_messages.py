class ConverterErrorMsg:
    # 自定义算子入图文档
    CUSTOM_OP_DOC = "Refer to Custom Op Guide: https://www.hiascend.com/document/detail/zh/Pytorch/730/modthirdparty/torchairuseguide/torchair_00055.html"

    # 实现converter
    CUSTOM_CONVERTER_DOC = f"Please implement the converter, {CUSTOM_OP_DOC}"

    # 安装CANN文档
    INSTALL_CANN_DOC = "To install CANN, please refer to: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/softwareinst/instg/instg_0000.html"

    # 查看PLOG日志引用
    PLOG_DOC = ("If you need to view logs to assist in positioning, "
                "you can set the environment variable ASCEND_GLOBAL_LOG_LEVEL and ASCEND_SLOG_PRINT_TO_STDOUT view op registration related logs. "
                "Variable usage reference: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/maintenref/envvar/envref_07_0122.html")

    # 不支持OpOverload实例
    NOT_OP_OVERLOAD = (
        "Failed to convert {target} to AscendIR: "
        "{target} is not an instance of OpOverload and does not support auto-generate converter."
    )

    # 不支持torch内置算子
    BUILTIN_OP = (
        "Failed to convert {target} to AscendIR: PyTorch built-in ops not support auto-generate converters. "
        f"{CUSTOM_CONVERTER_DOC}"
    )

    # 不支持scalar参数
    SCALAR_INPUT = (
        "Failed to converter {target} to AscendIR: this op has scalar input: {name}, not support auto-generate converter. "
        f"{CUSTOM_CONVERTER_DOC}"
    )

    # SO文件加载失败
    SO_LOAD_FAILED = (
        "Failed to load GetRegisteredIrDef from libge_runner.so "
        "Please make sure that CANN is installed correctly and that the CANN environment variables have been successfully loaded."
        f"{INSTALL_CANN_DOC}"
    )

    # IR未注册
    GE_IR_NOT_REGISTERED = (
        "No AscendIR {name} was found to be registered. Please make sure the custom op is successfully registered, "
        f"{PLOG_DOC}"
    )

    # tensor参数不匹配
    TENSOR_INPUTS_COUNT_MISMATCH = (
        "Failed to auto converter {target} to AscendIR: the number of torch tensor inputs does not "
        "match the AscendIR {ge_name} inputs. "
        "torch tensor inputs: {tensor_inputs}, AscendIR inputs: {ge_inputs}. "
        "You have two methods to handle this issue:\n"
        "1.Modify the torch and AscendIR parameters to match them. "
        f"2.{CUSTOM_CONVERTER_DOC}"
    )

    # 非tensor参数不匹配
    NON_TENSOR_INPUTS_COUNT_MISMATCH = (
        "Failed to auto converter {target} to AscendIR: the number of torch non-tensor inputs greater "
        "than the AscendIR {ge_name} attrs. "
        "torch non-tensor inputs: {non_tensor_inputs}, AscendIR attrs: {ge_attrs}. "
        "You have two methods to handle this issue:\n"
        "1.Modify the torch and AscendIR parameters to match them. "
        f"2.{CUSTOM_CONVERTER_DOC}"
    )

    OUTPUTS_COUNT_MISMATCH = (
        "Failed to auto converter {target} to AscendIR: the number of torch outputs does not "
        "match the AscendIR {ge_name} outputs. "
        "torch outputs count: {outputs_count}, AscendIR {ge_name} outputs: {ge_outputs_count}. "
        "You have two methods to handle this issue:\n"
        "1. Modify the torch and AscendIR parameters to match them. "
        f"2. {CUSTOM_CONVERTER_DOC}"
    )

    INPLACE_COUNT_MISMATCH = (
        "Failed to auto converter {target} to AscendIR: the number of inplace inputs for torch does not "
        "match the AscendIR {ge_name} inplace. "
        "torch inplace count: {inplace_count}, AscendIR inplace count: {ge_inplace_count}. "
        "You have two methods to handle this issue:\n"
        "1. Modify the torch and AscendIR parameters to match them. "
        f"2. {CUSTOM_CONVERTER_DOC}"
    )

    # 参数数量不匹配
    ARGS_COUNT_MISMATCH = (
        "Failed to convert torch args to AscendIR args: The AscendIR {op_type} expected {expected} args but got {actual}.\n"
        "1. If implementing the converter by yourself, please check the params of torchair.ge.custom_op(...) and AscendIR.\n"
        "2. If you are using auto-generated converter, please check the params of torch and AscendIR.\n"
        f"{CUSTOM_OP_DOC}"
    )

    # 输入类型错误 - 必需参数
    INPUT_TYPE_REQUIRED = (
        "Failed to convert torch args to AscendIR args: "
        "The AscendIR {op_type} input name: {name}, expected_type: {expected_type}, type must be Tensor.\n"
        "If implementing the converter by yourself, please check the params of torchair.ge.custom_op(...).\n"
        "If you are using auto-generated converter, please check the params of torch.\n"
        f"{CUSTOM_OP_DOC}"
    )

    # 输入类型错误 - 动态参数
    INPUT_TYPE_DYNAMIC = (
        "Failed to convert torch args to AscendIR args: "
        "The AscendIR {op_type} input name: {name}, expected_type: {expected_type}, type must be list or tuple.\n"
        "If implementing the converter by yourself, please check the params of torchair.ge.custom_op(...).\n"
        "If you are using auto-generated converter, please check the params of torch.\n"
        f"{CUSTOM_OP_DOC}"
    )

    # 输入类型错误 - 可选参数
    INPUT_TYPE_OPTIONAL = (
        "Failed to convert torch args to AscendIR args: "
        "The AscendIR {op_type} input name: {name}, expected_type: {expected_type}, type must be Tensor or None.\n"
        "If implementing the converter by yourself, please check the params of torchair.ge.custom_op(...).\n"
        "If you are using auto-generated converter, please check the params of torch.\n"
        f"{CUSTOM_OP_DOC}"
    )

    # 输入类型定义非法
    INPUT_TYPE_ILLEGAL = (
        "Failed to convert torch args to AscendIR args: "
        "The AscendIR {op_type} input name: {name}, expected_type: {expected_type} is not legal.\n"
        "Please check the params definition of AscendIR {op_type}.\n"
        f"{CUSTOM_OP_DOC}"
    )

    # 属性类型非法
    ATTR_TYPE_ILLEGAL = (
        "Failed to convert torch args to AscendIR args: "
        "The AscendIR {op_type} attr type: {attr_type}, name: {name} is not legal.\n"
        "Please check the attrs definition of AscendIR {op_type}.\n"
        f"{CUSTOM_OP_DOC}"
    )
