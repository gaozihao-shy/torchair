import os
import sys
import itertools
from types import ModuleType
from typing import Union

import torch
from torch._inductor.codegen.common import IndentedBuffer
from npu_extension_for_inductor.common.asc_graph import ASCGraph, FusedASCGraph
from npu_extension_for_inductor.common.debug import save_asserts
from npu_extension_for_inductor.common.utils import camel_to_snake
from npu_extension_for_inductor.common.utils import load_autofuser


class KernelArg:
    def __init__(self, name, c_type):
        self.name = name
        self.c_type = c_type

    def __repr__(self):
        return self.name

    @property
    def signature(self):
        if self.c_type.endswith("*"):
            return f"{self.c_type}{self.name}"
        return f"{self.c_type} {self.name}"


class TensorArg(KernelArg):
    def __init__(self, name):
        super().__init__(name, "void *")


class StreamArg(KernelArg):
    def __init__(self, name):
        super().__init__(name, "void *")


class SymArg(KernelArg):
    def __init__(self, name):
        super().__init__(name, "int64_t")


def codegen_kernel_def(graph: FusedASCGraph, var_name=None) -> str:
    var_name = var_name or graph.name
    kernel_def = IndentedBuffer()
    graph_fn = graph.name

    graph_py_code = IndentedBuffer()
    graph_py_code.splice(f"from autofuse.pyautofuse import ascir")
    graph_py_code.splice(f'from autofuse.pyautofuse import Autofuser, AutofuserOptions')
    graph_py_code.splice(graph.codegen(graph.name))
    save_asserts(graph.name, graph_py_code.getvalue(), 'asc_graph.py')

    local_vars = dict()
    with load_autofuser(graph.name):
        try:
            exec(compile(graph_py_code.getvalue(), '<string>', 'exec'), globals(), local_vars)
        except Exception as e:
            raise RuntimeError(f"Failed to execute graph code:{graph_py_code.getvalue()} {e}") from e

    artifacts = dict()
    artifacts['name'] = graph.name
    artifacts['tiling_def'] = local_vars.get('tiling_def')
    artifacts['host_impl'] = local_vars.get('host_impl')
    artifacts['device_impl'] = local_vars.get('device_impl')
    artifacts['cpp_wrapper'] = codegen_cpp_wrapper(graph)

    if not all(v.strip() for v in artifacts.values()):
        raise RuntimeError(f"Failed to generate artifacts for kernel {graph.name}: {artifacts}")

    kernel_def.writeline(f"{graph_fn}_artifacts = {{}}")
    for k, v in artifacts.items():
        kernel_def.splice(f"{graph_fn}_artifacts['{k}'] = '''{v}'''")
    kernel_def.writeline(
        f"{var_name} = async_compile_ascendc(globals().get('async_compile', None), {graph_fn}_artifacts)")

    return kernel_def.getvalue()


def codegen_cpp_wrapper(graph: FusedASCGraph):
    wrapper = IndentedBuffer()
    inputs = [TensorArg(v) for v in graph.inputs]
    outputs = [TensorArg(v) for v in graph.outputs]
    symbols = [SymArg(str(v)) for v in graph.size_vars]
    stream = StreamArg("stream")
    tiling_dtype = f"AutofuseTilingData"

    all_args = [TensorArg(v) for v in graph.args] + symbols + [stream]
    signature = ', '.join([v.signature for v in all_args])
    buffer_assign = ''
    for in_name, out_name in zip(graph.inputs + graph.outputs, graph.inputs_outer + graph.outputs_outer):
        buffer_assign += f'\n    auto *{in_name} = {out_name};'
        buffer_assign += f'\n    DLOG() << "{in_name}: " << {in_name} << std::endl;'

    tiling_args = [v.name for v in symbols]
    tiling_signature = [v.signature for v in symbols]
    tiling_signature.append(f"{tiling_dtype} *tiling_data")
    tiling_signature.append(f"uint32_t *workspace_size")
    tiling_signature.append(f"uint32_t *block_dim")
    tiling_signature.append(f"void *resource_limit")
    pgo_tiling_signature = ["char* file"] + tiling_signature

    workspaces = [TensorArg("workspace")]
    launch_args = [v.name for v in itertools.chain(inputs, outputs, workspaces)]
    launch_signature = ["uint32_t block_dim", "void *stream"]
    launch_signature.extend([v.signature for v in itertools.chain(inputs, outputs, workspaces)])
    launch_signature.append(f"{tiling_dtype} *tiling_data")

    pgo_signature = [v.signature for v in itertools.chain(inputs, outputs)]
    pgo_signature.extend(["void *stream"])

    wrapper.splice(f'''
typedef int64_t (*TilingFuncType)({', '.join(tiling_signature)});
typedef int64_t (*LaunchFuncType)({', '.join(launch_signature)});
typedef int64_t (*PGOTilingFuncType)({', '.join(pgo_tiling_signature)});
static TilingFuncType tiling_fn = reinterpret_cast<TilingFuncType>(GetFunc("AutofuseTiling"));
static LaunchFuncType launch_fn = reinterpret_cast<LaunchFuncType>(GetFunc("AutofuseLaunch"));
static PGOTilingFuncType pgo_tiling_fn = reinterpret_cast<PGOTilingFuncType>(GetFunc("PgoAutofuseTiling"));
const static bool pgo_enable = std::getenv("EXPERIMENTAL_AUTOFUSE_PGO") != nullptr;

extern "C" int wrapper({signature}) {{
    {tiling_dtype} tiling_data;
    uint32_t workspace_size = 0;
    uint32_t block_dim = 0;
    int64_t result = 0;
    if (tiling_fn == nullptr || launch_fn == nullptr || ((pgo_tiling_fn == nullptr) && pgo_enable)) {{
        if (tiling_fn == nullptr) std::cerr << "{graph.name} kernel tiling func not found" << std::endl;
        if (launch_fn == nullptr) std::cerr << "{graph.name} kernel launch func not found" << std::endl;
        if (pgo_tiling_fn == nullptr) std::cerr << "{graph.name} kernel pgo tiling func not found" << std::endl;
        return -1;
    }}
    if (pgo_enable) {{
        result = pgo_tiling_fn((char *)config_file, {', '.join(tiling_args + ["&tiling_data", "&workspace_size", "&block_dim", "nullptr"])});
    }} else {{
        result = tiling_fn({', '.join(tiling_args + ["&tiling_data", "&workspace_size", "&block_dim", "nullptr"])});
    }}
    if (result != 0) {{
        std::cerr << "{graph.name} kernel tiling failed" << std::endl;
        return -1;
    }}

    void *current_stream = GetStream(stream);
    if (current_stream == nullptr) {{
        std::cerr << "{graph.name} kernel get stream failed" << std::endl;
        return -1;
    }}

    DLOG() << "block_dim: " << block_dim << std::endl;
    DLOG() << "stream: " << current_stream << std::endl;
    DLOG() << "workspace_size: " << workspace_size << std::endl;

    void *workspace = nullptr;
    if (workspace_size > 0) {{
        workspace = MallocWorkspace(workspace_size, current_stream);
        if (workspace == nullptr) {{
            std::cerr << "{graph.name} kernel malloc workspace failed" << std::endl;
            return -1;
        }}
    }}
    DLOG() << "workspace: " << workspace << std::endl;

    {buffer_assign}

    result = launch_fn({', '.join(["block_dim", "current_stream"] + launch_args + ["&tiling_data"])});
    if (workspace != nullptr) {{
        FreeWorkspace(workspace);
    }}
    if (result != 0) {{
        std::cerr << "{graph.name} kernel launch failed" << std::endl;
        return -1;
    }}
    return 0;
}}

extern "C" int wrapper_only_launch({', '.join(pgo_signature)}, uint32_t workspace_size, {tiling_dtype} *tiling_data) {{
    uint32_t block_dim = tiling_data->block_dim;
    if (launch_fn == nullptr) {{
        std::cerr << "{graph.name} kernel launch func not found" << std::endl;
        return -1;
    }}

    if (tiling_data == nullptr) {{
        std::cerr << "{graph.name} tiling data is null" << std::endl;
    }}

    void *current_stream = GetStream(stream);
    if (current_stream == nullptr) {{
        std::cerr << "{graph.name} kernel get stream failed" << std::endl;
        return -1;
    }}

    void *workspace = nullptr;
    if (workspace_size > 0) {{
        workspace = MallocWorkspace(workspace_size, current_stream);
        if (workspace == nullptr) {{
            std::cerr << "{graph.name} kernel malloc workspace failed" << std::endl;
            return -1;
        }}
    }}

    int64_t result = launch_fn({', '.join(["block_dim", "current_stream"] + launch_args + ["tiling_data"])});
    if (workspace != nullptr) {{
        FreeWorkspace(workspace);
    }}
    if (result != 0) {{
        std::cerr << "{graph.name} kernel launch failed" << std::endl;
        return -1;
    }}
    return 0;
}}
    ''')

    return wrapper.getvalue()


def codegen_pgo_def(graph: FusedASCGraph):
    pgo = IndentedBuffer()
    inputs = [TensorArg(v) for v in graph.inputs]
    outputs = [TensorArg(v) for v in graph.outputs]
    symbols = [SymArg(str(v)) for v in graph.size_vars]
    stream = StreamArg("stream")
    tiling_dtype = f"AutofuseTilingData"

    all_args = [TensorArg(v) for v in graph.args] + symbols + [stream]
    signature = ', '.join([v.signature for v in all_args])

    buffer_assign_pgo = ''
    for in_name, out_name in zip(graph.inputs + graph.outputs, graph.inputs_outer + graph.outputs_outer):
        buffer_assign_pgo += f'\n    auto *{in_name} = {out_name};'

    tiling_args = [v.name for v in symbols]
    tiling_signature = [v.signature for v in symbols]
    tiling_signature.append(f"{tiling_dtype} *tiling_data")
    tiling_signature.append(f"uint32_t *workspace_size")
    tiling_signature.append(f"uint32_t *block_dim")
    tiling_signature.append(f"void *resource_limit")

    pgo_launch_args = [v.name for v in itertools.chain(inputs, outputs)]
    pgo_signature = [v.signature for v in itertools.chain(inputs, outputs)]
    pgo_signature.extend(["void *stream"])
    pgo_tiling_signature = (["char* search_file", "char* config_file"] + tiling_signature
        + [v.signature for v in itertools.chain(inputs, outputs)]
        + ["void *stream", "void *prof_callback", "void *prof_batch_callback"])


    pgo.splice(f'''
typedef int64_t (*PgoTilingSearchType)({', '.join(pgo_tiling_signature)});
typedef int64_t (*WrapperOnlyLaunchFuncType)({', '.join(pgo_signature)}, uint32_t workspace_size, {tiling_dtype} *tiling_data);
static PgoTilingSearchType pgo_search_fn = reinterpret_cast<PgoTilingSearchType>(GetFunc("PgoTilingSearch"));
static WrapperOnlyLaunchFuncType wrapper_fn = reinterpret_cast<WrapperOnlyLaunchFuncType>(GetWrapperFunc("wrapper_only_launch"));

static size_t group_size = 1000;
static uint64_t loop = 10;
static double best_perf = DBL_MAX;

extern "C" aclError ProfOpSubscribe(uint32_t devId, const aclprofSubscribeConfig *profSubscribeConfig);
extern "C" aclError ProfOpUnSubscribe(uint32_t devId);

class PgoProfiler {{
public:
    PgoProfiler(uint64_t dataSize) : dataSize(dataSize), stopped(false) {{
        if (pipe(subFd) < 0) {{
            throw std::runtime_error("[Profiler] create pipe failed");
        }}
        config = aclprofCreateSubscribeConfig(1, ACL_AICORE_NONE, &subFd[1]);
        if (config == nullptr) {{
            throw std::runtime_error("[Profiler] aclprofCreateSubscribeConfig failed");
        }}
        if (aclrtGetDevice(&deviceId) != 0) {{
            throw std::runtime_error("[Profiler] aclrtGetDevice failed");
        }}
        if (ProfOpSubscribe(deviceId, config) != 0) {{
            throw std::runtime_error("[Profiler] ProfOpSubscribe failed");
        }}
        sub_thread = std::thread(&PgoProfiler::ProfDataRead, this, &subFd[0]);
    }}
    
    ~PgoProfiler() {{
        if (!stopped) {{
            Teardown();
        }}
    }}
    
    const std::map<uint64_t, uint64_t>& GetProfilingMap() const {{
        return profilingMap;
    }}
    
    bool Success() {{
        bool flag = profilingMap.size() == dataSize;
        if (!flag) {{
            std::cerr << "[PGO] [Profiler] profilingMap size " << profilingMap.size() << " not equals to dataSize " << dataSize << std::endl;
        }}
        return flag;
    }}
    
    void Teardown() {{
        if (stopped) {{
            return;
        }}
        if (ProfOpUnSubscribe(deviceId) != ACL_SUCCESS) {{
            std::cerr << "[PGO] [Profiler] ProfOpUnSubscribe failed" << std::endl;
        }}
        sub_thread.join();
        close(subFd[0]);
        if (aclprofDestroySubscribeConfig(config) != ACL_SUCCESS) {{
            std::cerr << "[PGO] [Profiler] aclprofDestroySubscribeConfig failed" << std::endl;
        }}
        stopped = true;
    }}

private:
    void GetProfileInfo(void *data, uint32_t len) {{
        uint32_t opNumber = 0;
        if (aclprofGetOpNum(data, len, &opNumber) != ACL_SUCCESS) {{
            std::cerr << "[PGO] [Profiler] aclprofGetOpNum failed" << std::endl;
        }}
        for (uint32_t i = 0; i < opNumber; ++i) {{
            uint64_t opStart = aclprofGetOpStart(data, len, i);
            uint64_t opDuration = aclprofGetOpDuration(data, len, i);
            profilingMap[opStart] = opDuration;
        }}
    }}
    
    void *ProfDataRead(void *fd) {{
        uint64_t bufferSize = 0;
        if (aclprofGetOpDescSize(&bufferSize) != ACL_SUCCESS) {{
            std::cerr << "[PGO] [Profiler] aclprofGetOpDescSize failed" << std::endl;
        }}
        uint64_t readBufLen = bufferSize * dataSize;
        char *readBuf = new char[readBufLen];
        auto dataLen = read(*(int*)fd, readBuf, readBufLen);
        while (dataLen > 0) {{
            GetProfileInfo(readBuf, dataLen);
            memset(readBuf, 0, bufferSize);
            dataLen = read(*(int*)fd, readBuf, readBufLen);
        }}
        delete []readBuf;
        return nullptr;
    }}

private:
    int subFd[2];
    aclprofSubscribeConfig *config;
    int32_t deviceId;
    std::thread sub_thread;
    uint64_t dataSize;
    std::map<uint64_t, uint64_t> profilingMap;
    bool stopped;
}};

int ProfilingBatchProcess({', '.join(pgo_signature)}, uint32_t workspace_size, std::vector<AutofuseTilingDataPerf>::iterator begin, std::vector<AutofuseTilingDataPerf>::iterator end) {{
    static int64_t count = 0;
    count++;
    
    uint64_t batch_size = end - begin;
    PgoProfiler profiler(batch_size * loop);
    int64_t result = 0;
    for (auto it = begin; it != end; ++it) {{
        it->best_perf = DBL_MAX;
        {tiling_dtype} tilingData = it->tiling_data;
        for (uint64_t i = 0; i < loop; ++i) {{
            result = wrapper_fn({', '.join(pgo_launch_args + ["stream", "workspace_size", "&tilingData"])});
            if (result != 0) {{
                std::cerr << "[PGO] {graph.name} ProfilingBatchProcess launch failed loop:" << i << std::endl;
                return -1;
            }}
        }}
    }}
    result = aclrtSynchronizeStream(stream);
    if (result != 0) {{
        std::cerr << "[PGO] {graph.name} ProfilingBatchProcess sync stream failed" << std::endl;
        return -1;
    }}
    profiler.Teardown();
    if (!profiler.Success()) {{
        return -1;
    }}
    
    const std::map<uint64_t, uint64_t>& profiling_map = profiler.GetProfilingMap();
    auto it = profiling_map.begin();
    for (uint64_t i = 0; i < batch_size; ++i) {{
        int total_duration = 0;
        for (uint64_t j = 0; j < loop; ++j) {{
            total_duration += it->second;
            std::advance(it, 1);
        }}
        double average_duration = static_cast<double>(total_duration) / loop;
        (begin + i)->best_perf = average_duration;
        if (best_perf > average_duration) {{
            best_perf = average_duration;
        }}
        DLOG() << "average_duration:" << average_duration << " best_perf:" << best_perf << " count:" << count << " batch_size:" << batch_size << std::endl;
    }}
    return 0;
}}

extern "C" long int PGOGetProfilingBatch({', '.join(pgo_signature)}, uint32_t workspace_size, std::vector<AutofuseTilingDataPerf> *profiles) {{
    int case_num = profiles->size();
    DLOG() << "{graph.name} PGOGetProfilingBatch case_num:" << case_num << std::endl;
    int64_t result = 0;
    auto it = profiles->begin();
    while (it != profiles->end()) {{
        auto end_it = (it + group_size >= profiles->end()) ? profiles->end() : it + group_size;
        size_t start_index = std::distance(profiles->begin(), it);
        for (int i = 0; i < 3; i++) {{
            result = ProfilingBatchProcess({', '.join(pgo_launch_args + ["stream", "workspace_size"])}, it, end_it);
            if (result != 0) {{
                std::cerr << "[PGO] {graph.name} ProfilingBatchProcess failed at start_index:" << start_index << " retry time:" << i << std::endl;
            }} else {{
                break;
            }}
        }}
        it = end_it;
    }}
    return 0;
}}

extern "C" long int PGOGetProfiling({', '.join(pgo_signature)}, uint32_t workspace_size, {tiling_dtype}* tilingData, double* outCostTime) {{    
    *outCostTime = DBL_MAX;
    static int64_t count = 0;
    count++;
    
    PgoProfiler profiler(loop);
    int64_t result = 0;
    for (uint64_t j = 0; j < loop; ++j) {{
        result = wrapper_fn({', '.join(pgo_launch_args + ["stream", "workspace_size", "tilingData"])});
        if (result != 0) {{
            std::cerr << "[PGO] {graph.name} launch failed loop:" << j << std::endl;
            return -1;
        }}
    }}
    
    result = aclrtSynchronizeStream(stream);
    if (result != 0) {{
        std::cerr << "[PGO] {graph.name} aclrtSynchronizeStream failed" << std::endl;
        return -1;
    }}
    profiler.Teardown();
    if (!profiler.Success()) {{
        return -1;
    }}
    
    const std::map<uint64_t, uint64_t>& profiling_map = profiler.GetProfilingMap();
    int total_duration = 0;
    for (const auto& pair : profiling_map) {{
        total_duration += pair.second;
    }}
    double average_duration = static_cast<double>(total_duration) / loop;
    *outCostTime = average_duration;

    if (best_perf > *outCostTime) {{
        best_perf = *outCostTime;
    }}
    DLOG() << "average_duration:" << *outCostTime << " best_perf:" << best_perf << " count:" << count << std::endl;
    return 0;
}}

extern "C" int pgo({signature}) {{
    {tiling_dtype} tiling_data = {{0}};
    uint32_t workspace_size = 0;
    uint32_t block_dim = 0;
    if (pgo_search_fn == nullptr || wrapper_fn == nullptr) {{
        if (pgo_search_fn == nullptr) std::cerr << "[PGO] {graph.name} pgo search func not found" << std::endl;
        if (wrapper_fn == nullptr) std::cerr << "[PGO] {graph.name} wrapper func not found" << std::endl;
        return -1;
    }}
    
    stream = GetStream(stream);
    if (stream == nullptr) {{
        std::cerr << "{graph.name} kernel get stream failed" << std::endl;
        return -1;
    }}

    {buffer_assign_pgo}

    int64_t result = pgo_search_fn((char*)search_file, (char *)config_file, {', '.join(tiling_args + ["&tiling_data", "&workspace_size", "&block_dim", "nullptr"] + pgo_launch_args + ["stream", "reinterpret_cast<void*>(PGOGetProfiling)", "reinterpret_cast<void*>(PGOGetProfilingBatch)"])});
    if (result != 0) {{
        std::cerr << "[PGO] {graph.name} profiling failed" << std::endl;
        return -1;
    }}

    return 0;
}}

    ''')

    return pgo.getvalue()