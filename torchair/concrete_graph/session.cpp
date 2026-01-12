#include <dlfcn.h>
#include <chrono>
#include <future>
#include <utility>
#include <nlohmann/json.hpp>

#include "checker.h"
#include "logger.h"
#include "session.h"

#include <ATen/record_function.h>
#include "acl/acl_rt.h"
#include "acl/acl_tdt.h"
#include "acl/acl_mdl.h"
#include "ge/ge_api_types.h"
#include "ge/ge_api.h"
#include "hdc_channel.h"
#include "npu_aoe.h"

namespace {
std::unique_ptr<ge::Session> global_ge_session = nullptr;
void *libge_runner_handle = nullptr;
std::optional<nlohmann::json> g_cached_dump_root;
constexpr std::array<std::pair<std::string_view, std::string_view>, 6> dump_mappings = {{
  {"ge.exec.dumpPath", "dump_path"},
  {"ge.exec.dumpMode", "dump_mode"},
  {"ge.exec.dumpData", "dump_data"},
  {"ge.exec.dumpLayer", "layer"},
  {"ge.exec.dumpStep", "dump_step"},
  {"ge.quant_dumpable", "quant_dumpable"}
}};

bool IsGraphNeedLogChannel(const ge::Graph &graph) {
  const static std::string kPrintV2OpType = "PrintV2";
  for (auto &node : graph.GetAllNodes()) {
    ge::AscendString op_type("");
    if ((node.GetType(op_type) == ge::GRAPH_SUCCESS) && (op_type.GetString() == kPrintV2OpType)) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> GetNodesWithEnableDump(const ge::Graph &graph) {
  std::vector<std::string> result;
  const ge::AscendString enable_dump_attr_name = "_enable_data_dump";
  for (auto &node : graph.GetAllNodes()) {
    ge::AscendString attr_value("True");
    if (node.GetAttr(enable_dump_attr_name, attr_value) == ge::GRAPH_SUCCESS) {
      ge::AscendString op_type("");
      if (node.GetType(op_type) == ge::GRAPH_SUCCESS) {
        result.push_back(std::string(op_type.GetString()));
      }
    }
  }
  return result;
}

std::optional<std::filesystem::path> GenerateDumpOptionsJson(
  const std::map<ge::AscendString, ge::AscendString> &ge_options,
  const ge::Graph &graph) {
  bool any_present = false;
  for (const auto &m : dump_mappings) {
	auto v = tng::GetOptFromGeOptions(ge_options, m.first);
    if (v && !v->empty()) {
	  any_present = true;
	  break;
	}
  }
  if (!any_present) {
    TNG_LOG(INFO) << "No dump options found in ge_options; skip writing dump_options.json";
    return std::nullopt;
  }

  ge::AscendString name = "";
  graph.GetName(name);
  nlohmann::json model_entry = { {"model_name", name.GetString()} };

  auto graph_nodes = GetNodesWithEnableDump(graph);
  std::unordered_set<std::string> uniq_layers;
  auto dump_layer = tng::GetOptFromGeOptions(ge_options, "ge.exec.dumpLayer");
  if (dump_layer && !dump_layer->empty()) {
    for (auto &s : tng::SplitTrim(*dump_layer)) {
	  uniq_layers.insert(s);
	}
  }
  for (auto &s : graph_nodes) {
    uniq_layers.insert(s);
  }
  if (!uniq_layers.empty()) {
    model_entry["layer"] = nlohmann::json::array();
    for (auto &s : uniq_layers) {
	  model_entry["layer"].push_back(s);
	}
  }

  // 合并到全局缓存：若缓存存在则追加，否则按 ge_options 构建并缓存
  if (g_cached_dump_root.has_value()) {
    auto &cached = *g_cached_dump_root;
    if (!cached.contains("dump") || !cached["dump"].is_object()) {
      cached["dump"] = nlohmann::json::object();
    }
    auto &dump = cached["dump"];
    if (!dump.contains("dump_list") || !dump["dump_list"].is_array()) {
      dump["dump_list"] = nlohmann::json::array();
    }
    dump["dump_list"].push_back(model_entry);
  } else {
    nlohmann::json dump;
    for (const auto &m : dump_mappings) {
      if (m.first == "ge.exec.dumpLayer") {
	    continue;
	  }
	  auto value = tng::GetOptFromGeOptions(ge_options, m.first);
      if (value && !value->empty()) {
        dump[std::string(m.second)] = *value;
      }
    }
    dump["dump_list"] = nlohmann::json::array({ model_entry });
    nlohmann::json root;
    root["dump"] = std::move(dump);
    g_cached_dump_root = std::move(root);
  }

  const std::filesystem::path dir_path = std::filesystem::current_path() / "ge_dump_data_json";
  std::error_code ec;
  std::filesystem::create_directories(dir_path, ec);
  if (ec) {
    TNG_LOG(ERROR) << "Failed to create or access directory " << dir_path.string() << " : " << ec.message();
    return std::nullopt;
  }

  std::string timestamp = tng::MakeTimestamp();
  if (timestamp.empty()) {
    TNG_LOG(ERROR) << "Failed to generate timestamp";
    return std::nullopt;
  }
  std::filesystem::path out_path = dir_path / ("dump_options_" + timestamp + ".json");

  try {
    std::ofstream ofs(out_path);
    ofs.exceptions(std::ofstream::failbit | std::ofstream::badbit);
    ofs << g_cached_dump_root->dump(4);
    TNG_LOG(INFO) << "Dump options written to " << out_path.string();
    return out_path;
  } catch (const std::ios_base::failure &e) {
    TNG_LOG(ERROR) << "Failed to write dump options to " << out_path.string() << ": " << e.what();
    return std::nullopt;
  }
}
}  // namespace

namespace tng {

Session &Session::GetInstance() {
  static Session instance;
  return instance;
}

Status Session::Initialize(const std::map<std::string, std::string> &options) {
  if (initialized_) {
    return status_;
  }
  std::lock_guard<std::mutex> const lock(mu_);
  if (initialized_) {
    return status_;
  }

  std::map<ge::AscendString, ge::AscendString> ge_options;
  TNG_LOG(INFO) << "Initializing GE with options:";
  for (const auto &option : options) {
    TNG_LOG(INFO) << "  " << option.first << ": " << option.second;
    if (option.first == "ge_run_with_torch_npu") {
      run_with_torch_npu_ = option.second == "1";
      continue;
    }
    if (option.first == "ge_dump_with_acl_config") {
      TNG_RETURN_IF_ERROR(AclDumpConfigInit(option.second, aclmd_initialized_));
      aclmd_initialized_ = true;
      continue;
    }
    ge_options[option.first.c_str()] = option.second.c_str();
  }

  ge_options_ = ge_options;

  auto iter = ge_options.find(ge::AscendString(ge::OPTION_EXEC_DEVICE_ID));
  TNG_ASSERT(iter != ge_options.end(), "Device id is not specified when initializing GE");
  // the context will switch after ge Session created
  // set device index in option in order to keep original context
  device_index_ = static_cast<int32_t>(std::atoi(iter->second.GetString()));
  TNG_ASSERT(device_index_ >= 0, "device_index_ = %d, assert device_index_ >= 0 failed!", device_index_);

  if (ge::GEInitialize(ge_options) != ge::SUCCESS) {
    status_ = Status::Error("Failed to initialize GE %s", compat::GeErrorStatus().GetErrorMessage());
  } else {
    (void)ge_options.emplace(ge::AscendString("ge.session_device_id"), iter->second);
    global_ge_session = std::make_unique<ge::Session>(ge_options);
    if (global_ge_session == nullptr) {
      status_ = Status::Error("Failed to create GE session");
    }
  }

  auto ret = aclrtSetDevice(device_index_);
  TNG_ASSERT(ret == ACL_ERROR_NONE, "ACL set device id failed, return %d", ret);

  if (!get_ge_func_) {
    TNG_RETURN_IF_ERROR(GetGeFunc());
  }
  
  initialized_ = true;
  return status_;
}

Status Session::EnsureInitialized() {
  if (initialized_) {
    return status_;
  }
  return Status::Error("Session is not initialized");
}

Status Session::GetGeFunc() {
  libge_runner_handle = dlopen("libge_runner.so", RTLD_NOW);
  TNG_ASSERT_NOTNULL(libge_runner_handle, "libge_runner.so dlopen failed, %s", dlerror());

  fast_load_graph_ = reinterpret_cast<GeSessionLoadGraphFunc *>(dlsym(libge_runner_handle, "GeSessionLoadGraph"));
  fast_execute_graph_async_ =
      reinterpret_cast<GeFastExecuteGraphFunc *>(dlsym(libge_runner_handle, "GeSessionExecuteGraphWithStreamAsync"));
  get_registered_ir_def_ = 
      reinterpret_cast<GeGetRegisteredIrDefFunc *>(dlsym(libge_runner_handle, "GetRegisteredIrDef"));
  get_string_infos_ = 
      reinterpret_cast<GeGetStringInfosFunc *>(dlsym(libge_runner_handle, "GEStreamAllocationSummaryGetStringInfos"));   
  
  TNG_LOG(DEBUG) << "In current cann version"
                 << ", FastLoadGraph api is " << (IsFastLoadGraphSupported() ? "supported" : "unsupported")
                 << ", FastExecuteGraph api is " << (IsFastExecuteGraphSupported() ? "supported" : "unsupported")
                 << ", GetRegisteredIr api is " << (IsGetRegisteredIrDefSupported() ? "supported" : "unsupported")
                 << ", GetStringInfos api is " << (IsGetStringInfosSupported() ? "supported" : "unsupported");
  get_ge_func_ = true;
  return Status::Success();
}

Status Session::Finalize() {
  if (!initialized_) {
    return Status::Success();
  }

  TNG_LOG(DEBUG) << "Start to synchronize device in Finalize.";
  auto sync_ret = aclrtSynchronizeDevice();
  if (sync_ret != ACL_ERROR_NONE) {
    TNG_LOG(ERROR) << "ACL synchronize device failed in Finalize, return " << sync_ret;
  } else {
    TNG_LOG(DEBUG) << "ACL synchronize device success in Finalize.";
  }

  if (aclmd_initialized_) {
    (void)AclDumpConfigFinalize();
  }

  initialized_ = false;

  global_ge_session.reset(nullptr);
  StopStdoutChannel(device_index_);  // Stopped after all graph run finished

  fast_load_graph_ = nullptr;
  fast_execute_graph_async_ = nullptr;
  get_registered_ir_def_ = nullptr;
  if (libge_runner_handle) {
    dlclose(libge_runner_handle);
    libge_runner_handle = nullptr;
  }
  if (!run_with_torch_npu_) {
    TNG_LOG(DEBUG) << "Start to GEFinalize.";
    TNG_ASSERT_GE_OK(ge::GEFinalize());
  }

  auto result = Status::Success();
  if (auto_tune_init_) {
    result = NpuAoe::GetInstance().AoeTuningFinalize();
  }

  aclrtContext detect_context = aclrtContext();
  auto ctx_ret = aclrtGetCurrentContext(&detect_context);
  auto ctx_ptr = (ctx_ret == ACL_ERROR_NONE) ? detect_context : nullptr;

  get_ge_func_ = false;
  aclmd_initialized_ = false;

  TNG_LOG(DEBUG) << "After torchair finalize, got context pointer: " << ctx_ptr
                 << ", and the initialized flag is set to " << initialized_;

  return result;
}

Status Session::AddGraph(uint32_t id, const ge::Graph &graph,
                         const std::map<ge::AscendString, ge::AscendString> &options) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());

  if (IsGraphNeedLogChannel(graph)) {
    TNG_RETURN_IF_ERROR(StartStdoutChannel(device_index_));
  }

  if (auto p = GenerateDumpOptionsJson(ge_options_, graph)) {
    TNG_RETURN_IF_ERROR(AclDumpConfigInit(p->string(), aclmd_initialized_));
    aclmd_initialized_ = true;
  } else {
    TNG_LOG(INFO) << "No dump JSON generated";
  }

  TNG_ASSERT_GE_OK(global_ge_session->AddGraph(id, graph, options));
  TNG_LOG(INFO) << "Success to add graph, graph id :" << id;

  return Status::Success();
}

Status Session::CompileGraph(uint32_t id, std::shared_ptr<ge::CompiledGraphSummary> &summary) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  
  std::future<Status> future = std::async(std::launch::async, [&]() {
    auto start = std::chrono::high_resolution_clock::now();
    auto ret = aclrtSetDevice(device_index_);
    TNG_ASSERT(ret == ACL_ERROR_NONE, "ACL set device id failed, return %d", ret);
    TNG_ASSERT_GE_OK(global_ge_session->CompileGraph(id));
    auto end = std::chrono::high_resolution_clock::now();
    auto warning_msg = tng::LogLevelEnable(tng::LogLevel::WARNING) ? ge::GEGetWarningMsgV2().GetString() : nullptr;
    if (warning_msg != nullptr && strlen(warning_msg) != 0) {
      TNG_LOG(WARNING) << "During Compile Graph, a warn message occurred. Please refer to the details：" << warning_msg;
    }
    TNG_LOG(EVENT) << "Compile Graph " << id << " consume: "
                    << (std::chrono::duration_cast<std::chrono::milliseconds>(end - start)).count()
                    << " ms.";
    if (summary == nullptr) {
      summary = global_ge_session->GetCompiledGraphSummary(id);
      TNG_ASSERT_NOTNULL(summary, "Failed get compiled summary of graph %d", id);
    }
    if(IsGetStringInfosSupported()) {
      std::map<ge::AscendString, std::vector<ge::AscendString>> graph_to_string_infos;
      ge::Status status = get_string_infos_(*summary, graph_to_string_infos);
      if (status != ge::SUCCESS) {
        TNG_LOG(DEBUG) << "Get stream allocation summary failed! This situation happens rarely but not never!";
      } else {
        TNG_LOG(INFO) << "---------- Stream Allocation Summary ----------";
        for(const auto& kv : graph_to_string_infos) {
          const char* graph_label = kv.first.GetString();
          const std::vector<ge::AscendString> logical_streams_info = kv.second;
          for (const auto& logical_stream_info : logical_streams_info) {
            TNG_LOG(INFO) << "Graph Label: " << graph_label << "  Logical Stream Information: " << logical_stream_info.GetString();
          }
        TNG_LOG(INFO) << "-----------------------------------------------"; 
        }
      }
    }
    return Status::Success();
  });

  return future.get();
}

Status Session::AutoTuneGraph(const ge::Graph &graph, const std::map<ge::AscendString, ge::AscendString> &options,
                              const std::vector<ge::Tensor> &example_inputs, void *stream) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());

  TNG_LOG(INFO) << "Auto tuning graph";
  TNG_RETURN_IF_ERROR(NpuAoe::GetInstance().AoeTuningInitialize(options.at("work_path"), options.at("aoe_mode")));
  auto_tune_init_ = true;
  {
    ge::Graph clone_graph("aoe_aopied_graph");
    TNG_ASSERT_GE_OK(clone_graph.CopyFrom(graph));

    (void)NpuAoe::GetInstance().RunAoeTuning(clone_graph, options, example_inputs, stream, global_ge_session.get());
  }
  return Status::Success();
}

Status Session::RemoveGraph(uint32_t id) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());

  TNG_ASSERT_GE_OK(global_ge_session->RemoveGraph(id));
  TNG_LOG(INFO) << "Success to remove graph, graph id :" << id;

  return Status::Success();
}

Status Session::RegisterExternalAllocator(const void *const stream, std::shared_ptr<ge::Allocator> allocator) {
  TNG_ASSERT_GE_OK(global_ge_session->RegisterExternalAllocator(stream, allocator));
  return Status::Success();
}

Status Session::RunGraph(uint32_t id, const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs,
                         void *stream) {
  RECORD_FUNCTION("RunGraph", {});
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_LOG(DEBUG) << "Start to session run graph " << id;

  if (stream == nullptr) {
    TNG_ASSERT_GE_OK(global_ge_session->RunGraph(id, inputs, outputs));
  } else {
    TNG_ASSERT_GE_OK(global_ge_session->RunGraphWithStreamAsync(id, stream, inputs, outputs));
  }

  return Status::Success();
}

Status Session::SetGraphConstMemoryBase(uint32_t id, const void *const memory, size_t size) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_GE_OK(global_ge_session->SetGraphConstMemoryBase(id, memory, size));
  return Status::Success();
}

Status Session::SetGraphFixedFeatureMemoryBase(uint32_t id, const void *const memory, size_t size) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_GE_OK(global_ge_session->SetGraphFixedFeatureMemoryBase(id, memory, size));
  return Status::Success();
}

Status Session::UpdateGraphFeatureMemoryBase(uint32_t id, const void *const memory, size_t size) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_GE_OK(global_ge_session->UpdateGraphFeatureMemoryBase(id, memory, size));
  return Status::Success();
}

Status Session::UpdateGraphRefreshableFeatureMemoryBase(uint32_t id, const void *const memory, size_t size) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_GE_OK(global_ge_session->UpdateGraphRefreshableFeatureMemoryBase(id, memory, size));
  return Status::Success();
}

Status Session::FastLoadGraph(uint32_t graph_id, const std::map<ge::AscendString, ge::AscendString> &option,
                              void *stream) {
  RECORD_FUNCTION("LoadGraph", {});
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_NOTNULL(fast_load_graph_, "FastLoadGraph is unsupported, please dont use it in current cann version.");
  TNG_LOG(DEBUG) << "Start to session load graph " << graph_id <<", load options:";
  for (const auto &opt : option) {
    TNG_LOG(DEBUG) << "  " << opt.first.GetString() << ": " << opt.second.GetString();
  }

  TNG_ASSERT_GE_OK(fast_load_graph_(*global_ge_session, graph_id, option, stream));
  TNG_LOG(INFO) << "Success to load graph, graph id :" << graph_id;
  return Status::Success();
}

Status Session::FastExecuteGraph(uint32_t graph_id, const std::vector<gert::Tensor> &inputs,
                                 std::vector<gert::Tensor> &outputs, void *stream) {
  RECORD_FUNCTION("ExecuteGraph", {});
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_NOTNULL(fast_execute_graph_async_,
                     "FastExecuteGraph is unsupported, please dont use it in current cann version.");
  TNG_LOG(DEBUG) << "Start to session execute graph " << graph_id;

  TNG_ASSERT_GE_OK(fast_execute_graph_async_(*global_ge_session, graph_id, stream, inputs, outputs));
  return Status::Success();
}

Status Session::GeGetRegisteredIrDef(const char *op_type, 
                              std::vector<std::pair<ge::AscendString, ge::AscendString>> &inputs,
                              std::vector<std::pair<ge::AscendString, ge::AscendString>> &outputs,
                              std::vector<std::pair<ge::AscendString, ge::AscendString>> &attrs) {
  TNG_RETURN_IF_ERROR(EnsureInitialized());
  TNG_ASSERT_NOTNULL(get_registered_ir_def_,
                     "GetRegisteredIrDef is unsupported, please dont use it in current cann version.");
  TNG_LOG(DEBUG) << "Start to get registeref ir " << op_type;
  ge::Status status = get_registered_ir_def_(op_type, inputs, outputs, attrs);
  if (status != ge::SUCCESS) {
    return Status::Error("Can not get %c ir def", op_type);
  }
  return Status::Success();
}

Status Session::AclDumpConfigInit(const std::string &dump_path, bool need_init) {
  if (!need_init) {
    auto init_ret = aclmdlInitDump();
    TNG_ASSERT(init_ret == ACL_ERROR_NONE, "Fail in acl init dump, return %d", init_ret);
  }
  auto dump_ret = aclmdlSetDump(const_cast<char *>(dump_path.c_str()));
  TNG_ASSERT(dump_ret == ACL_ERROR_NONE, "Fail in acl set dump, return %d", dump_ret);
  TNG_LOG(DEBUG) << "Success to config aclmd dump";
  return Status::Success();
}

Status Session::AclDumpConfigFinalize() {
  auto dump_ret = aclmdlFinalizeDump();
  TNG_ASSERT(dump_ret == ACL_ERROR_NONE, "Fail in acl finalize dump, return %d", dump_ret);
  TNG_LOG(DEBUG) << "Success to finalize aclmd dump";
  return Status::Success();
}
}  // namespace tng
