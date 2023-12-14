import os
import json
import re
import itertools
import tempfile
from _ctypes import Structure, byref
from ctypes import cdll, c_size_t, c_int64
import subprocess
from enum import Enum

import torch
from torch._inductor.codegen.common import IndentedBuffer
from npu_extension_for_inductor.common.op_code import OpCode, OpProto
from npu_extension_for_inductor.common.utils import torch_type_to_acl_type


def _camel_to_snake(name):
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
    return re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1).lower()


def debug(func):
    def wrapper(*args, **kwargs):
        buf = IndentedBuffer()
        buf.writeline(f'#ifdef INDUCTOR_DEBUG')
        ret = func(*args, **kwargs)
        buf.splice(ret)
        buf.writeline(f'#endif')
        return buf

    return wrapper


class AclnnArg:
    def __init__(self, name):
        self.name = name
        self.trace = None
        self.inner = name

    def __call__(self, *args):
        if not self.trace:
            self.trace = f"{self.name}->"
        self.trace = f"{self.trace}({', '.join(args)})"
        return self

    def __getattr__(self, item):
        if not self.trace:
            self.trace = f"{self.name}->{item}"
        else:
            self.trace = f"{self.trace}.{item}"
        return self

    def __str__(self):
        v = self.trace
        self.trace = None
        return v

    def pre(self):
        return None

    def post(self):
        return None


class TensorArg(AclnnArg):
    def __init__(self, name):
        super().__init__(name)
        self.inner = f"{name}Tensor"
        self.signature = f"Tensor *{name}"

    def pre(self):
        buf = IndentedBuffer()
        buf.writeline(f"auto {self.name}Addr = {self.data_ptr};")
        buf.splice(f"""
        #ifdef CPU_ONLY
        auto {self.name}Size = [&{self.name}]() {{
            size_t size = 2U; // FP16
            for (size_t i = 0; i < {self.shape.dim_num}; i++) {{
                size *= {self.shape.dims}[i];
            }}
            return size;
        }}();
        ASSERT_ACL_SUCCESS(aclrtMalloc(&{self.name}Addr, {self.name}Size, ACL_MEM_MALLOC_NORMAL_ONLY));
        ASSERT_ACL_SUCCESS(aclrtMemcpy({self.name}Addr, {self.name}Size, {self.data_ptr}, {self.name}Size, ACL_MEMCPY_HOST_TO_DEVICE));
        #endif
        """)
        buf.writeline(
            f"auto {self.inner} = aclCreateTensor({self.shape.dims}, {self.shape.dim_num}, aclDataType({self.dtype}), nullptr, 0, ACL_FORMAT_ND, {self.shape.dims}, {self.shape.dim_num}, {self.name}Addr);")
        buf.splice(self.debug())
        return buf

    def post(self):
        buf = IndentedBuffer()
        buf.splice(f"""
        #ifdef CPU_ONLY
        ASSERT_ACL_SUCCESS(aclrtSynchronizeStream(nullptr));
        ASSERT_ACL_SUCCESS(aclrtMemcpy({self.data_ptr}, {self.name}Size, {self.name}Addr, {self.name}Size, ACL_MEMCPY_DEVICE_TO_HOST));
        ASSERT_ACL_SUCCESS(aclrtFree({self.name}Addr));
        #endif
        """)
        return buf

    @debug
    def debug(self):
        buf = IndentedBuffer()
        buf.splice(f"""
        auto {self.name}DebugString = [&{self.name}]() {{
            if ({self.shape.dim_num} == 0U) {{
                return std::string("[]");
            }}
            std::stringstream ss;
            ss << "[" << {self.shape.dims}[0];
            for (size_t i = 1; i < {self.shape.dim_num}; i++) {{
                ss << ", " << {self.shape.dims}[i];
            }}
            ss << "]";
            return ss.str();
        }}();
        """)
        buf.splice(f"""std::cerr << "KERNEL:{self.name} = Tensor(dtype=" << {self.dtype} <<
                         ", shape=" << {self.name}DebugString << ", addr=" << {self.data_ptr} << ")" << std::endl;""")
        return buf


class StreamArg(AclnnArg):
    def __init__(self, name):
        super().__init__(name)
        self.signature = f"aclrtStream {name}"

    def pre(self):
        return self.debug()

    @debug
    def debug(self):
        buf = IndentedBuffer()
        buf.writeline(f'std::cerr << "KERNEL:{self.name} = Stream(addr=" << {self.inner} << ")" << std::endl;')
        return buf


class CTensor(Structure):
    class Shape(Structure):
        MAX_DIM_NUM = 24
        _fields_ = [("dim_num", c_size_t), ("dims", c_int64 * MAX_DIM_NUM)]

    _fields_ = [("data_ptr", c_size_t), ("shape", Shape), ("dtype", c_int64)]

    C_DEFINE = """
static constexpr size_t MAX_DIM_NUM = 24;
struct Tensor {
    void *data_ptr = nullptr;
    struct Shape {
        size_t dim_num;
        int64_t dims[MAX_DIM_NUM];
    } shape;
    int32_t dtype = ACL_DT_UNDEFINED;
};"""


class AclnnKernelBin:
    def __init__(self, proto: OpProto):
        self.name = proto.name
        self.lib_file = f'{_camel_to_snake(self.name)}.so'

        self.header_file = None
        self.inputs = [TensorArg(v.name) for v in proto.inputs]
        self.outputs = [TensorArg(v.name) for v in proto.outputs]
        self.stream = StreamArg("stream")

        code = IndentedBuffer()
        signature = ', '.join([v.signature for v in itertools.chain(self.inputs, self.outputs, [self.stream])])
        signature = f'extern "C" aclError wrapper({signature})'
        code.writeline(signature)
        code.writeline('{')
        with code.indent():
            for arg in itertools.chain(self.inputs, self.outputs, [self.stream]):
                pre = arg.pre()
                if pre:
                    code.splice(pre)

            workspace_args = ', '.join([v.inner for v in itertools.chain(self.inputs, self.outputs)])
            code.writelines([
                "uint64_t workspace_size = 0U;",
                "void *workspace = nullptr;",
                "aclOpExecutor *handle = nullptr;",
                f"ASSERT_ACL_SUCCESS(aclnn{self.name}GetWorkspaceSize({workspace_args}, &workspace_size, &handle));",
                f"ASSERT_ACL_SUCCESS(aclnn{self.name}(workspace, workspace_size, handle, {self.stream.inner}));"
            ])

            for arg in itertools.chain(self.inputs, self.outputs, [self.stream]):
                post = arg.post()
                if post:
                    code.splice(post)

            code.writeline("return ACL_SUCCESS;")

        code.writeline('}')
        self.kernel_code = code

    def compile(self, *, cwd, compile_flags):
        wrapper = IndentedBuffer()
        wrapper.writeline(f'#include "acl/acl.h"')
        wrapper.writeline(f'#include "aclnn_{_camel_to_snake(self.name)}.h"')
        wrapper.writeline(f'#include <iostream>')
        wrapper.writeline(f'#include <sstream>')

        wrapper.splice("""
        #ifdef INDUCTOR_DEBUG
            #define LOG_ACL_SUCCESS(expr) std::cerr << "ACL_SUCCESS:" << (expr) << std::endl;
        #else
            #define LOG_ACL_SUCCESS(expr)
        #endif
        #define ASSERT_ACL_SUCCESS(expr) \\
            do { \\
                auto ret = (expr); \\
                if (ret != ACL_SUCCESS && ret != ACL_ERROR_REPEAT_INITIALIZE) { \\
                    auto err = aclGetRecentErrMsg(); \\
                    std::cerr << "ACL_ERROR:" << ret << ":" << (err == nullptr ? "unknown" : err) << std::endl; \\
                    return ret; \\
                } \\
                else { \\
                    LOG_ACL_SUCCESS(#expr); \\
                } \\
            } while (0)
        """)

        # TODO: Remove this once integrated to torch_npu
        wrapper.splice("""
        #ifdef CPU_ONLY
        static auto _ = [](){
            ASSERT_ACL_SUCCESS(aclInit(nullptr));
            ASSERT_ACL_SUCCESS(aclrtSetDevice(0));
            return ACL_SUCCESS;
        }();
        #endif
        """)

        wrapper.splice(CTensor.C_DEFINE)
        wrapper.splice(self.kernel_code)

        os.makedirs(cwd, exist_ok=True)
        kernel_file = os.path.join(cwd, "kernel.cpp")
        with open(kernel_file, 'w') as f:
            f.write(wrapper.getrawvalue())

        args = ["g++", "-shared", "-fPIC", "-DINDUCTOR_DEBUG", "-DCPU_ONLY", "-o", self.lib_file,
                kernel_file] + compile_flags
        print(' '.join(args), flush=True)
        subprocess.run(args, cwd=cwd, check=True)

        return os.path.join(cwd, self.lib_file)


class AclnnPrj:
    def __init__(self, root: str, src: OpCode):
        self.root = os.path.join(root, "aclnn")
        self.kernel_path = os.path.join(root, "kernel")
        self.host = os.path.join(self.root, "op_host")
        self.device = os.path.join(self.root, "op_kernel")
        self.src = src
        self.proto = self.src.proto
        self.vendor = "inductor_npu"
        self.opp_path = os.getenv("ASCEND_OPP_PATH", "/usr/local/Ascend/latest/opp")
        self.ascend_path = os.path.dirname(self.opp_path)

    def create(self, *, core_type):
        os.makedirs(self.root, exist_ok=True)
        op_name = self.proto.name
        op_name_snake = _camel_to_snake(op_name)
        config_path = os.path.join(self.root, f"{op_name}.json")
        with open(config_path, 'w') as f:
            f.write("[")
            json.dump(self.proto.json, f, indent=4)
            f.write("]")
        args = ["msopgen", "gen", "-i", config_path, "-lan", "cpp", "-c", core_type, "-out", self.root]
        print(' '.join(args), flush=True)
        subprocess.run(args, check=True)

        assert os.path.exists(self.host)
        assert os.path.exists(self.device)

        cmake_presets = os.path.join(self.root, "CMakePresets.json")
        assert os.path.exists(cmake_presets)
        with open(cmake_presets, 'r') as f:
            cmake_presets_json = json.load(f)
        cmake_presets_json["configurePresets"][0]["cacheVariables"]["ASCEND_CANN_PACKAGE_PATH"][
            "value"] = self.ascend_path
        cmake_presets_json["configurePresets"][0]["cacheVariables"]["vendor_name"]["value"] = self.vendor
        with open(cmake_presets, 'w') as f:
            json.dump(cmake_presets_json, f)

        tiling_file = os.path.join(self.host, f"{op_name_snake}_tiling.h")
        op_host_file = os.path.join(self.host, f"{op_name_snake}.cpp")
        op_kernel_file = os.path.join(self.device, f"{op_name_snake}.cpp")

        for f, content in [(tiling_file, self.src.tiling), (op_host_file, self.src.host),
                           (op_kernel_file, self.src.device)]:
            with open(f, 'w') as f:
                f.write(content)

    def load_kernel(self, *, env: dict = None, cwd=None):
        env = env or {}
        args = [f"{k}={v}" for k, v in env.items()] + ['./build.sh']
        subprocess.run(args, cwd=self.root, check=True)

        import glob
        pkgs = glob.glob(os.path.join(self.root, "build_out", "*.run"))
        assert len(pkgs) == 1, str(pkgs)
        subprocess.run([f"{pkgs[0]}"], cwd=os.path.join(self.root, "build_out"), check=True)

        compile_flags = [f"-I{self.ascend_path}/include"]
        compile_flags.append(f"-I{self.opp_path}/vendors/{self.vendor}/op_api/include")
        compile_flags.append(f"-L{self.ascend_path}/lib64")
        compile_flags.append(f"-Wl,-rpath,{self.opp_path}/vendors/{self.vendor}/op_api/lib")
        compile_flags.append(f"-L{self.opp_path}/vendors/{self.vendor}/op_api/lib")
        compile_flags.append(f"-lcust_opapi")
        compile_flags.append(f"-lascendcl")

        kernel = AclnnKernelBin(self.proto)
        kernel_bin = kernel.compile(cwd=self.kernel_path, compile_flags=compile_flags)
        return AclnnKernel(kernel_bin)


class AclnnKernel:
    def __init__(self, kernel_bin: str):
        lib = cdll.LoadLibrary(kernel_bin)
        self.kernel = getattr(lib, f"wrapper")

    def __call__(self, *args: CTensor):
        args = [byref(arg) for arg in args]
        self.kernel(*args, None)  # No stream specified from python


class NpuInductorKernel:
    def __init__(self, aclnn_kernel: AclnnKernel):
        self.kernel = aclnn_kernel

    def __call__(self, *args: torch.Tensor):
        aclnn_args = []
        for arg in args:
            assert arg.is_contiguous()
            aclnn_args.append(CTensor(data_ptr=arg.data_ptr(), shape=CTensor.Shape(dim_num=arg.dim(), dims=(arg.shape)),
                                      dtype=torch_type_to_acl_type(arg.dtype)))
        self.kernel(*aclnn_args)


def compile(src: OpCode):
    prj = AclnnPrj(tempfile.mkdtemp(), src)
    core_type = os.getenv("NPU_CORE_TYPE", "ai_core-ascend910B1")
    prj.create(core_type=core_type)
    aclnn_kernel = prj.load_kernel(env={})
    return NpuInductorKernel(aclnn_kernel)
