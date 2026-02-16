// Reader for the OFMS weight format (see export/weights.py).
#pragma once

#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace ofm {

struct Tensor {
    std::vector<std::uint32_t> shape;
    std::vector<float> data;
};

class WeightFile {
public:
    // Throws std::runtime_error on malformed input or version mismatch.
    static WeightFile load(const std::string& path);

    // Returns the named tensor, verifying its shape.
    const Tensor& get(const std::string& name,
                      std::initializer_list<std::uint32_t> shape) const;
    const Tensor& get(const std::string& name) const;
    std::size_t count() const { return tensors_.size(); }

private:
    std::map<std::string, Tensor> tensors_;
};

}  // namespace ofm
