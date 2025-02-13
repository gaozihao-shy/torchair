#pragma once
#include <vector>
#include <memory>

#define INVALID_TIME -1
namespace ascend {
class Tensor;
class AscendRawTensor;
class AscendTensor;
class Operation;
class AscendFunction;
class AscendProgram;
class AscendRange;
class Element;
class OperationsViewer;
using AscendTensors = std::vector<std::shared_ptr<AscendTensor>>;
} // namespace ascend