#pragma once

#include <string>
#include <memory>
#include <vector>

#include "pre_def.h"
#include "data_type.h"

namespace ascend {
class Tensor {
public:
    std::shared_ptr<AscendTensor> storage;

    Tensor();
    ~Tensor();

    Tensor(std::shared_ptr<AscendTensor> s);

    Tensor(DataType t, std::vector<int> tshape, std::string tname = "", NodeType tnodetype = NodeType::LOCAL);

    Tensor(DataType t, std::vector<int> tshape, uint8_t *data, std::string tname) : Tensor(t, tshape, tname) {
        SetRawDataPtr(data);
    }

    Tensor(std::shared_ptr<AscendRawTensor> rawtensor, std::vector<int> toffset, std::vector<int> tshape,
        NodeType tnodetype = NodeType::LOCAL);

    Tensor &reduce(std::string operation, const std::vector<Tensor> &aggregation);

    Tensor &operator=(const Tensor &rhs);
    Tensor &operator=(Tensor &&rhs) noexcept;
    Tensor(const Tensor &rhs);
    Tensor(Tensor &&rhs) = default;

    bool CheckDataEqual(const Tensor &src);
    void DataCopy(const Tensor &src);
    [[nodiscard]] Tensor view(const std::vector<int> &new_shape, const std::vector<int> &new_offset) const;

    const AscendTensor *operator->() const { return storage.get(); }

    AscendTensor *operator->() { return storage.get(); }

    const AscendTensor &operator*() const { return *storage; }

    AscendTensor &operator*() { return *storage; }

    void operator<<(Tensor right);

    void SetRawDataPtr(uint8_t *data);
    uint8_t *getRawDataPtr() const;
    DataType GetDataType() const;
    std::vector<int> GetShape() const;
    
private:
    Tensor &internalReduce(
        std::string operation, std::vector<Tensor>::const_iterator begin, std::vector<Tensor>::const_iterator end);
	std::shared_ptr<int> memoryAddress_;
};

std::ostream &operator<<(std::ostream &os, const Tensor &tensor);
} // namespace ascend
