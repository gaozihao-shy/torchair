#include "interface.h"

#include "function_loader.h"
#include "graph/utils/tensor_adapter.h"
#include <iostream>

namespace tng {
namespace interface {

#undef LOAD_FUNCTION
#define LOAD_FUNCTION(func_name)                \
  REGISTER_FUNCTION(libgraph_base, func_name)
#undef GET_FUNC
#define GET_FUNC(func_name)                      \
  GET_FUNCTION(libgraph_base, func_name)

REGISTER_LIBRARY(libgraph_base)
LOAD_FUNCTION(Reset)

bool HaveAlignedPtrResetWithParam(){
  static int check_have_new_func = -1;
  if (check_have_new_func == -1) {
    std::cout<<"====start get func====, ";
    auto func = GET_FUNC(Reset);
    check_have_new_func = func==nullptr? 0:1;
    std::cout<<"====result is "<<check_have_new_func<<std::endl;
  }
  std::cout<<"====result is "<<check_have_new_func<<std::endl;
  return check_have_new_func;
}

} // namespace interface
} // namespace tng
