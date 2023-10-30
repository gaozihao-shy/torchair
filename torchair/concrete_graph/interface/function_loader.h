#include <mutex>
#include <memory>
#include <string>
#include <unordered_map>

namespace tng {

/**
  This class is used to store function address of the specified so by so_name in the process.
  */
class FunctionLoader {
public:

  // construct by so name
  explicit FunctionLoader(const std::string& so_name);

  ~FunctionLoader();

  // set default function address by function name
  void SetDefaultFunc(const std::string& func_name);

  // get function address by function name
  void* GetFunc(const std::string& func_name);

private:
  mutable std::mutex mu_;
  std::string so_name_;
  void* dlopen_handle_ = nullptr;
  mutable std::unordered_map<std::string, void*> registry_;
}; // class FunctionLoader


namespace function_register {

/**
  This class is used to register function name and function address.
  */
class FunctionRegister {
public:

  static FunctionRegister* GetInstance();

  // this API is used to store so name and FunctionLoader class
  void Register(const std::string &so_name, ::std::unique_ptr <FunctionLoader> &loader_ptr);

  // this API is used to store so name and function name
  void Register(const std::string &so_name, const std::string &func_name);

  //this API is used to get the function address by library and function name.
  void* GetFunc(const std::string& so_name, const std::string& func_name);

private:
  FunctionRegister() = default;
  mutable std::mutex mu_;
  mutable std::unordered_map<std::string, ::std::unique_ptr<FunctionLoader>> registry_;
}; // class FunctionRegister

/**
  This class is the helper of FunctionRegister.
  */
class FunctionRegisterBuilder {
public:

    // register so name and so function address
  FunctionRegisterBuilder(const std::string& so_name, ::std::unique_ptr<FunctionLoader>& loder_ptr);

    // register so name and function name
  FunctionRegisterBuilder(const std::string& so_name, const std::string& func_name);

}; // class FunctionRegisterBuilder

} // namespace function_register

#define REGISTER_LIBRARY(so_name)                                                   \
  auto library_##so_name =                                                          \
    ::std::unique_ptr<tng::FunctionLoader>(new tng::FunctionLoader(#so_name));      \
  static tng::function_register::FunctionRegisterBuilder                            \
    register_library_##so_name(#so_name, library_##so_name);

#define REGISTER_FUNCTION(so_name, func_name)                                       \
  static tng::function_register::FunctionRegisterBuilder                            \
    register_function_##func_name(#so_name, #func_name);

#define GET_FUNCTION(so_name, func_name)                                            \
  tng::function_register::FunctionRegister::GetInstance()->GetFunc(#so_name, #func_name);

} // tng
