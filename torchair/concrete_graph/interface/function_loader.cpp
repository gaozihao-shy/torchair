#include "function_loader.h"

#include <dlfcn.h>
#include <c10/util/Exception.h>

namespace tng {

FunctionLoader::FunctionLoader(const std::string &so_name) {
  this->so_name_ = so_name + ".so";
}

FunctionLoader::~FunctionLoader() {
  if (this->dlopen_handle_ != nullptr) {
    dlclose(this->dlopen_handle_);
  }
}

void FunctionLoader::SetDefaultFunc(const std::string &func_name) {
  this->registry_[func_name] = nullptr;
}

void *FunctionLoader::GetFunc(const std::string &func_name) {
  if (this->dlopen_handle_ == nullptr) {
    auto dlopen_handle = dlopen(this->so_name_.c_str(), RTLD_LAZY);
    if (dlopen_handle == nullptr) {
      AT_ERROR(dlerror());
      return nullptr;
    }
    this->dlopen_handle_ = dlopen_handle;
  }

  auto itr = registry_.find(func_name);
  if (itr == registry_.end()) {
    AT_ERROR("function(", func_name, ") is not registered.");
    return nullptr;
  }

  if (itr->second != nullptr) {
    return itr->second;
  }

  auto func = dlsym(this->dlopen_handle_, func_name.c_str());
  if (func == nullptr) {
    return nullptr;
  }
  this->registry_[func_name] = func;
  return func;
}

namespace function_register {

FunctionRegister *FunctionRegister::GetInstance() {
  static FunctionRegister instance;
  return &instance;
}

void FunctionRegister::Register(const std::string &so_name, ::std::unique_ptr <FunctionLoader> &loder_ptr) {
  std::lock_guard <std::mutex> lock(mu_);
  registry_.emplace(so_name, std::move(loder_ptr));
}

void FunctionRegister::Register(const std::string &so_name, const std::string &func_ame) {
  auto itr = registry_.find(so_name);
  if (itr == registry_.end()) {
    AT_ERROR(so_name, " library should register first.");
    return;
  }
  itr->second->SetDefaultFunc(func_ame);
}

void *FunctionRegister::GetFunc(const std::string &so_name, const std::string &func_name) {
  auto itr = registry_.find(so_name);
  if (itr != registry_.end()) {
    return itr->second->GetFunc(func_name);
  }
  return nullptr;
}

//
FunctionRegisterBuilder::FunctionRegisterBuilder(const std::string &so_name,
                                                 ::std::unique_ptr <FunctionLoader> &loder_ptr) {
  FunctionRegister::GetInstance()->Register(so_name, loder_ptr);
}

FunctionRegisterBuilder::FunctionRegisterBuilder(const std::string &so_name, const std::string &func_name) {
  FunctionRegister::GetInstance()->Register(so_name, func_name);
}

} // namespace function_register
} // tng
