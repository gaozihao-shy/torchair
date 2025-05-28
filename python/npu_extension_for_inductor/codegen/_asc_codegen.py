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
    graph_py_code.splice(f"from pyautofuse import ascir")
    graph_py_code.splice(f'from pyautofuse import Autofuser, AutofuserOptions')
    graph_py_code.splice(graph.codegen())
    graph_py_code.splice(f'''
    fuser = Autofuser(AutofuserOptions(graph_type=1))
    scheduled_{graph.name} = fuser.schedule({graph.name})
    tiling_def, host_impl, device_impl = fuser.codegen(scheduled_{graph.name})
    ''')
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

    buffer_assign_pgo = ''
    for in_name, out_name in zip(graph.inputs + graph.outputs, graph.inputs_outer + graph.outputs_outer):
        buffer_assign_pgo += f'\n    auto *{in_name} = {out_name};'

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

    wrapper.splice(f'''
typedef int64_t (*TilingFuncType)({', '.join(tiling_signature)});
typedef int64_t (*LaunchFuncType)({', '.join(launch_signature)});
typedef int64_t (*PGOTilingFuncType)({', '.join(pgo_tiling_signature)});
static TilingFuncType tiling_fn = reinterpret_cast<TilingFuncType>(GetFunc("AutofuseTiling"));
static LaunchFuncType launch_fn = reinterpret_cast<LaunchFuncType>(GetFunc("AutofuseLaunch"));
static PGOTilingFuncType pgo_tiling_fn = reinterpret_cast<PGOTilingFuncType>(GetFunc("PgoAutofuseTiling"));
// static PGOTilingFuncType pgo_search_fn = reinterpret_cast<PGOTilingFuncType>(GetFunc("PgoTilingSearch"));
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

extern "C" int wrapper_pgo_search({signature}) {{
    //{tiling_dtype} tiling_data;
    //uint32_t workspace_size = 0;
    //uint32_t block_dim = 0;
    //if (pgo_search_fn == nullptr) {{
    //    std::cerr << "{graph.name} kernel pgo search tiling func not found" << std::endl;
    //    return -1;
    //}}
    //int64_t result = pgo_search_fn((char *)search_file, {', '.join(tiling_args + ["&tiling_data", "&workspace_size", "&block_dim", "nullptr"])});
    //if (result != 0) {{
    //    std::cerr << "{graph.name} kernel tiling failed" << std::endl;
    //    return -1;
    //}}
    //DLOG() << "PGP block_dim: " << block_dim << std::endl;
    return 0;
}}

extern "C" int wrapper_pgo_mspti({signature}, uint32_t workspace_size, {tiling_dtype} *tiling_data) {{
    uint32_t block_dim = tiling_data->block_dim;
    if (tiling_fn == nullptr || launch_fn == nullptr) {{
        if (tiling_fn == nullptr) std::cerr << "{graph.name} kernel tiling func not found" << std::endl;
        if (launch_fn == nullptr) std::cerr << "{graph.name} kernel launch func not found" << std::endl;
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

    {buffer_assign_pgo}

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
    #pgo_tiling_signature = ["char* file"] + tiling_signature

    # mspti_pgo_tiling_all_args = [TensorArg(v) for v in graph.args] + symbols + [stream]
    mspti_pgo_tiling_signature = ', '.join([v.signature for v in all_args])

    workspaces = [TensorArg("workspace")]
    launch_args = [v.name for v in itertools.chain(inputs, outputs, workspaces)]
    launch_signature = ["uint32_t block_dim", "void *stream"]
    launch_signature.extend([v.signature for v in itertools.chain(inputs, outputs, workspaces)])
    pgo_tiling_signature = ["char* file"] + tiling_signature + [v.signature for v in itertools.chain(inputs, outputs)] + ["void *stream", "void *prof_callback"]
    launch_signature.append(f"{tiling_dtype} *tiling_data")

    pgo_all_args = [TensorArg(v) for v in graph.args] + symbols
    pgo_args = [v.name for v in pgo_all_args]
    pgo_inpu_output_args = [TensorArg(v) for v in graph.args]
    pgo_inpu_output_args_name = [v.name for v in pgo_inpu_output_args]

    wrapper.splice(f'''
typedef int64_t (*PgoTilingSearchType)({', '.join(pgo_tiling_signature)});
typedef int64_t (*WrapperFuncType)({signature}, uint32_t workspace_size, {tiling_dtype} *tiling_data);
static PgoTilingSearchType pgo_search_fn = reinterpret_cast<PgoTilingSearchType>(GetFunc("PgoTilingSearch"));
static WrapperFuncType wrapper_fn = reinterpret_cast<WrapperFuncType>(GetWrapperFunc("wrapper_pgo_mspti"));

#define ALIGN_SIZE (8)
#define ALIGN_BUFFER(buffer, align)         \\\\
    (((uintptr_t) (buffer) & ((align)-1)) ? ((buffer) + (align) - ((uintptr_t) (buffer) & ((align)-1))) : (buffer))

static std::map<uint64_t, msptiActivity*> g_profiling_map;
static uint64_t loop = 10;
static int batch_max_retry_num = 100;
static int max_flush_times = 5;

static const char* GetActivityKindString(msptiActivityKind kind) {{
    static const std::unordered_map<msptiActivityKind, const char*> STRING_MAP = {{
        {{MSPTI_ACTIVITY_KIND_INVALID, "INVALID"}},
        {{MSPTI_ACTIVITY_KIND_MARKER, "MARKER"}},
        {{MSPTI_ACTIVITY_KIND_KERNEL, "KERNEL"}},
        {{MSPTI_ACTIVITY_KIND_API, "API"}},
        {{MSPTI_ACTIVITY_KIND_HCCL, "HCCL"}},
        {{MSPTI_ACTIVITY_KIND_MEMORY, "MEMORY"}},
        {{MSPTI_ACTIVITY_KIND_MEMSET, "MEMSET"}},
        {{MSPTI_ACTIVITY_KIND_MEMCPY, "MEMCPY"}},
        {{MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, "CORRELATION"}}
    }};
    auto it = STRING_MAP.find(kind);
    return it != STRING_MAP.end() ? it->second : "<unknown>";
}}

static const char* GetResultCodeString(msptiResult result) {{
    static const std::unordered_map<msptiResult, const char*> STRING_MAP = {{
        {{MSPTI_SUCCESS, "SUCCESS"}},
        {{MSPTI_ERROR_INVALID_PARAMETER, "ERROR_INVALID_PARAMETER"}},
        {{MSPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED, "MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED"}},
        {{MSPTI_ERROR_DEVICE_OFFLINE, "DEVICE_OFFLINE"}},
        {{MSPTI_ERROR_QUEUE_EMPTY, "QUEUE_EMPTY"}},
        {{MSPTI_ERROR_INNER, "ERROR_INNER"}}
    }};

    auto it = STRING_MAP.find(result);
    return it != STRING_MAP.end() ? it->second : "<unknown>";
}}

void UserBufferRequest(uint8_t **buffer, size_t *size, size_t *maxNumRecords) {{
    DLOG() << "[mspti] UserBufferRequest..." << std::endl;
    uint8_t *pBuffer = reinterpret_cast<uint8_t *>(malloc(16 * 1024 * 1024 + ALIGN_SIZE));
    *buffer = ALIGN_BUFFER(pBuffer, ALIGN_SIZE);
    *size = 16 * 1024 * 1024;
    *maxNumRecords = 0;
}}

void UserBufferComplete(uint8_t *buffer, size_t size, size_t validSize) {{
    DLOG() << "[mspti] UserBufferComplete, address: " << reinterpret_cast<uintptr_t>(buffer) << ", size: " << size 
    << ", valid size: " << validSize << std::endl;
    if (validSize > 0) {{
        msptiActivity *pRecord = NULL;
        msptiResult status = MSPTI_SUCCESS;
        do {{
            status = msptiActivityGetNextRecord(buffer, validSize, &pRecord);
            if (status == MSPTI_SUCCESS) {{
                if (pRecord->kind == MSPTI_ACTIVITY_KIND_KERNEL) {{
                    msptiActivityKernel* kernelRecord = (msptiActivityKernel*)pRecord;
                    msptiActivity* pRecordCopy = (msptiActivity *)malloc(sizeof(msptiActivityKernel));
                    memset(pRecordCopy, 0, sizeof(msptiActivityKernel));
                    memcpy(pRecordCopy, kernelRecord, sizeof(msptiActivityKernel));
                    g_profiling_map[kernelRecord->start] = pRecordCopy;

                }} else {{
                    DLOG() << "[mspti] [" << GetActivityKindString(pRecord->kind) << "] ignored" << std::endl;
                }}
            }} else if (status == MSPTI_ERROR_MAX_LIMIT_REACHED) {{
                break;
            }} else {{
                DLOG() << "[mspti] Consume data fail error is" << GetResultCodeString(status) << std::endl;
                break;
            }}
        }} while (1);
    }}
    free(buffer);
}}

void SetUpMspti(msptiSubscriberHandle* subscriber) {{
    DLOG() << "[mspti] setup mspti" << std::endl;
    msptiSubscribe(subscriber, nullptr, nullptr);
    msptiActivityRegisterCallbacks(UserBufferRequest, UserBufferComplete);
    msptiActivityEnable(MSPTI_ACTIVITY_KIND_KERNEL);
}}

void TearDownMspti(msptiSubscriberHandle* subscriber) {{
    DLOG() << "[mspti] tear down mspti" << std::endl;
    msptiUnsubscribe(*subscriber);
    msptiActivityDisable(MSPTI_ACTIVITY_KIND_KERNEL);
    msptiActivityFlushAll(1);
}}

int64_t LoadTilingData(const char *search_file, std::vector<{tiling_dtype}> *tiling_list) {{
    std::ifstream inFile(search_file);
    if (!inFile.is_open()) {{
        std::cerr << "[PGO] {graph.name} search.txt not exist" << std::endl;
        return -1;
    }}
    std::string line;
    while (std::getline(inFile, line)) {{
        std::istringstream iss1(line);
        std::string byte_size, value;
        {tiling_dtype} tiling;
        char* ptr = (char*)&tiling;
        while (std::getline(iss1, byte_size, ' ') && std::getline(iss1, value, ';')) {{
            int size = std::stoi(byte_size);
            uint64_t number = std::stoull(value);
            if (size == 4) {{
                (*(int*)ptr) = (int)number;
            }} else if (size == 8) {{
                (*(uint64_t*)ptr) = number;
            }} else if (size == 2) {{
                (*(short*)ptr) = (short)number;
            }} else if (size == 1) {{
                (*(char*)ptr) = (char)number;
            }}
            ptr += size;
        }}

        tiling_list->push_back(tiling);
    }}
    inFile.close();
    return 0;
}}

int64_t PgoBatchProcess({mspti_pgo_tiling_signature}, uint32_t workspace_size, std::vector<{tiling_dtype}>::iterator begin, 
std::vector<{tiling_dtype}>::iterator end, size_t begin_index, std::vector<std::pair<int, float>> *result_list) {{
    int batch_size = end - begin;
    msptiSubscriberHandle subscriber;
    SetUpMspti(&subscriber);
    
    int64_t result = -1;
    int i = 0;
    for (auto it = begin; it != end; ++it, ++i) {{
        {tiling_dtype} tiling = *it;
        for (int j = 0; j < loop; ++j) {{
            result = wrapper_fn({', '.join(pgo_args + ["stream", "workspace_size", "&tiling"])});
            if (result != 0) {{
                std::cerr << "[PGO] {graph.name} launch failed case_num:" << begin_index + i << ", loop:" << j << std::endl;
                TearDownMspti(&subscriber);
                return -1;
            }}
        }}
    }}

    result = aclrtSynchronizeStream(stream);
    if (result != 0) {{
        std::cerr << "[PGO] {graph.name} sync stream failed, begin_index:" << begin_index << std::endl;
        TearDownMspti(&subscriber);
        return -1;
    }}
    TearDownMspti(&subscriber);

    int flush_count = 0;
    while (g_profiling_map.size() < batch_size * loop && flush_count < max_flush_times) {{
      flush_count++;
      DLOG() << "begin_index: " << begin_index << ", g_profiling_map size = " << g_profiling_map.size() << " < " 
      << batch_size * loop << ", flush count:" << flush_count << std::endl;
      SetUpMspti(&subscriber);
      TearDownMspti(&subscriber);
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }}

    DLOG() << "batch size: " << batch_size << ", g_profiling_map size: " << g_profiling_map.size() << std::endl;
    if (g_profiling_map.size() < batch_size * loop) {{
        std::cerr << "[PGO] {graph.name} batch_size * loop not equals to g_profiling_map size" << std::endl;
        return -1;
    }}

    auto it = g_profiling_map.begin();
    for (uint64_t i = 0; i < batch_size; ++i) {{
        int loop_count = 0;
        int total_duration = 0;
        for (uint64_t j = 0; j < loop; ++j) {{
            msptiActivityKernel* kernel = reinterpret_cast<msptiActivityKernel*>(it->second);
            total_duration += kernel->end - kernel->start;
            std::advance(it, 1);
        }}
        auto tiling_data = *(begin + i);
        float average_duration = static_cast<float>(total_duration) / loop;
        result_list->push_back(std::make_pair(begin_index + i, average_duration));
        DLOG() << "Tiling case: " << begin_index + i << ", valid count: " << loop << ", average duration: "
        << average_duration << ", tilingdata[block_dim:" << tiling_data.block_dim << ",corenum:" << tiling_data.corenum
        << ",ub_size:" << tiling_data.ub_size << ",tiling_key:" << tiling_data.tiling_key << ",hbm_size:" << tiling_data.hbm_size 
        // << ",z0t_size:" << tiling_data.z0t_size << ",z0Tb_size:" << tiling_data.z0Tb_size  << "]" << std::endl;
        << "]" << std::endl;
    }}
    return 0;
}}

extern "C" long int PGOGetProfiling({mspti_pgo_tiling_signature}, uint32_t workspace_size, AutofuseTilingData* tilingData, double* outCostTime) {{
    g_profiling_map.clear();
    msptiSubscriberHandle subscriber;
    SetUpMspti(&subscriber);

    int batch_size = 1;
    int64_t result = -1;
    int i = 0;

    for (int j = 0; j < loop; ++j) {{
        result = wrapper_fn({', '.join(pgo_args + ["stream", "workspace_size", "tilingData"])});
        if (result != 0) {{
            // std::cerr << "[PGO] {graph.name} launch failed case_num:" << begin_index + i << ", loop:" << j << std::endl;
            TearDownMspti(&subscriber);
            return -1;
        }}
    }}


    result = aclrtSynchronizeStream(stream);
    if (result != 0) {{
        // std::cerr << "[PGO] {graph.name} sync stream failed, begin_index:" << begin_index << std::endl;
        TearDownMspti(&subscriber);
        return -1;
    }}

    int flush_count = 0;
    while (g_profiling_map.size() < batch_size * loop && flush_count < max_flush_times) {{
      flush_count++;
      //DLOG() << "begin_index: " << begin_index << ", g_profiling_map size = " << g_profiling_map.size() << " < " 
      //<< batch_size * loop << ", flush count:" << flush_count << std::endl;
      SetUpMspti(&subscriber);
      TearDownMspti(&subscriber);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }}
    TearDownMspti(&subscriber);

    DLOG() << "batch size: " << batch_size << ", g_profiling_map size: " << g_profiling_map.size() << std::endl;
    if (g_profiling_map.size() < batch_size * loop) {{
        std::cerr << "[PGO] {graph.name} batch_size * loop not equals to g_profiling_map size" << std::endl;
        return -1;
    }}

    auto it = g_profiling_map.begin();
    for (uint64_t i = 0; i < batch_size; ++i) {{
        int loop_count = 0;
        int total_duration = 0;
        for (uint64_t j = 0; j < loop; ++j) {{
            msptiActivityKernel* kernel = reinterpret_cast<msptiActivityKernel*>(it->second);
            total_duration += kernel->end - kernel->start;
            std::advance(it, 1);
        }}
        //auto tiling_data = *(begin + i);
        double average_duration = static_cast<double>(total_duration) / loop;
        *outCostTime = average_duration;
        //result_list->push_back(std::make_pair(begin_index + i, average_duration));
        //DLOG() << "Tiling case: " << begin_index + i << ", valid count: " << loop << ", average duration: "
        //<< average_duration << ", tilingdata[block_dim:" << tiling_data.block_dim << ",corenum:" << tiling_data.corenum
        //<< ",ub_size:" << tiling_data.ub_size << ",tiling_key:" << tiling_data.tiling_key << ",hbm_size:" << tiling_data.hbm_size 
        // << ",z0t_size:" << tiling_data.z0t_size << ",z0Tb_size:" << tiling_data.z0Tb_size  << "]" << std::endl;
        //<< "]" << std::endl;
    }}
    DLOG() << "outCostTime:" << *outCostTime << std::endl;
    return 0;
}}

int64_t WriteConfigFile({tiling_dtype} *tiling) {{
    std::ofstream outFile(config_file);
    if (!outFile.is_open()) {{
        std::cerr << "[PGO] write config file failed" << std::endl;
        return -1;
    }}
    outFile << "1" << std::endl;
    outFile << sizeof(tiling->block_dim)  << " " << tiling->block_dim  << ";";
    outFile << sizeof(tiling->corenum)    << " " << tiling->corenum    << ";";
    outFile << sizeof(tiling->ub_size)    << " " << tiling->ub_size    << ";";
    outFile << sizeof(tiling->tiling_key) << " " << tiling->tiling_key << ";";
    outFile << sizeof(tiling->hbm_size)   << " " << tiling->hbm_size   << ";";
    // outFile << sizeof(tiling->s0)         << " " << tiling->s0         << ";";
    // outFile << sizeof(tiling->s1)         << " " << tiling->s1         << ";";
    // outFile << sizeof(tiling->z0t_size)   << " " << tiling->z0t_size   << ";";
    // outFile << sizeof(tiling->z0Tb_size)  << " " << tiling->z0Tb_size  << ";" << std::endl;
    outFile.close();
    return 0;
}}

int64_t MsptiPgoTiling({mspti_pgo_tiling_signature}, {tiling_dtype} *tiling_data, uint32_t workspace_size, const char *search_file) {{
    auto start_pgo_tiling = std::chrono::high_resolution_clock::now();

    std::vector<{tiling_dtype}> tiling_list;
    int64_t result = LoadTilingData(search_file, &tiling_list);
    if (result != 0) {{
        std::cerr << "[PGO] {graph.name} load tiling data failed" << std::endl;
        return -1;
    }}
    int case_num = tiling_list.size();
    DLOG() << "{graph.name} load tiling data finished, case num: " << case_num << std::endl;

    const size_t group_size = 1000;
    std::vector<std::pair<int, float>> result_list;
    for (auto it = tiling_list.begin(); it < tiling_list.end(); it += group_size) {{
        auto end_it = (it + group_size > tiling_list.end()) ? tiling_list.end() : it + group_size;
        int retry_count = 0;
        size_t begin_index = std::distance(tiling_list.begin(), it);
        while (true) {{
            g_profiling_map.clear();
            result = PgoBatchProcess({', '.join(pgo_args + ["stream", "workspace_size"])}, it, end_it, begin_index, &result_list);
            retry_count++;
            if (result == 0 || retry_count >= batch_max_retry_num) {{
                break;
            }}
        }}
        if (result != 0) {{
            std::cerr << "[PGO] {graph.name} PgoBatchProcess failed at begin_index: "<< begin_index << std::endl;
            return -1;
        }}
    }}

    DLOG() << "{graph.name} case num: " << case_num << ", result_list size: " << result_list.size() << std::endl;
    std::sort(result_list.begin(), result_list.end(), [](const auto& a, const auto& b) {{
        return a.second < b.second;
    }});

    std::pair<int, float> best_pair = result_list[0];
    DLOG() << "{graph.name} best tiling case index = " << best_pair.first << ", everage duration = "
    << best_pair.second << std::endl;
    {tiling_dtype} best_tiling_data = tiling_list[best_pair.first];
    DLOG() << "{graph.name} best Tiling data [block_dim:" << best_tiling_data.block_dim << ",corenum:" 
    << best_tiling_data.corenum << ",ub_size:" << best_tiling_data.ub_size << ",tiling_key:" 
    << best_tiling_data.tiling_key << ",hbm_size:" << best_tiling_data.hbm_size // << ",z0t_size:"
    // << best_tiling_data.z0t_size << ",z0Tb_size:" << best_tiling_data.z0Tb_size
    << "]" << std::endl;

    std::pair<int, float> worst_pair = result_list[result_list.size() - 1];
    {tiling_dtype} worst_tiling_data = tiling_list[worst_pair.first];
    DLOG() << "{graph.name} worst tiling case index = " << worst_pair.first << ", everage duration = "
    << worst_pair.second << std::endl;
    DLOG() << "{graph.name} worst Tiling data [block_dim:" << worst_tiling_data.block_dim << ",corenum:"
    << worst_tiling_data.corenum << ",ub_size:" << worst_tiling_data.ub_size << ",tiling_key:"
    << worst_tiling_data.tiling_key << ",hbm_size:" << worst_tiling_data.hbm_size << ",z0t_size:"
    // << worst_tiling_data.z0t_size << ",z0Tb_size:" << worst_tiling_data.z0Tb_size
    << "]" << std::endl;

    tiling_data = &best_tiling_data;
    WriteConfigFile(tiling_data);
    auto end_pgo_tiling = std::chrono::high_resolution_clock::now();
    auto pgo_tiling_duration = std::chrono::duration_cast<std::chrono::seconds>(end_pgo_tiling - start_pgo_tiling).count();
    double pgo_tiling_duration_minute = static_cast<double>(pgo_tiling_duration) / 60;
    pgo_tiling_duration_minute = std::round(pgo_tiling_duration_minute * 100) / 100;
    DLOG() << "{graph.name} tiling cost: " << pgo_tiling_duration_minute << "m(" << pgo_tiling_duration << "s)" << std::endl;
    return 0;
}}


extern "C" int pgo({signature}) {{
    {tiling_dtype} tiling_data;
    uint32_t workspace_size = 0;
    uint32_t block_dim = 0;
    if (pgo_search_fn == nullptr || wrapper_fn == nullptr) {{
        if (pgo_search_fn == nullptr) std::cerr << "[PGO] {graph.name} pgo search func not found" << std::endl;
        if (wrapper_fn == nullptr) std::cerr << "[PGO] {graph.name} wrapper func not found" << std::endl;
        return -1;
    }}

    void *current_stream = GetStream(stream);
    if (current_stream == nullptr) {{
        std::cerr << "[PGO] {graph.name} kernel get stream failed" << std::endl;
        return -1;
    }}

    int64_t result = pgo_search_fn((char *)config_file, {', '.join(tiling_args + ["&tiling_data", "&workspace_size", "&block_dim", "nullptr"] + pgo_inpu_output_args_name + ["current_stream", "reinterpret_cast<void*>(PGOGetProfiling)"])});
    // result = MsptiPgoTiling({', '.join(pgo_args + ["current_stream", "&tiling_data", "workspace_size", "search_file"])});
    if (result != 0) {{
        std::cerr << "[PGO] {graph.name} mspti profiling failed" << std::endl;
        return -1;
    }}

    return 0;
}}

    ''')

    return wrapper.getvalue()