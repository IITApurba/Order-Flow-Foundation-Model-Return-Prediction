#include "ofm/loader.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

#include "ofm/tokenizer.hpp"

namespace ofm {
namespace {

// Limits that reject corrupt headers before any large allocation.
constexpr std::uint32_t kMaxTensors = 256;
constexpr std::uint32_t kMaxName = 128;
constexpr std::uint32_t kMaxDims = 4;
constexpr std::uint64_t kMaxElements = 1u << 24;

void read_exact(std::ifstream& in, void* out, std::size_t bytes) {
    in.read(static_cast<char*>(out), static_cast<std::streamsize>(bytes));
    if (!in) throw std::runtime_error("weight file is truncated");
}

std::uint32_t read_u32(std::ifstream& in) {
    std::uint32_t value = 0;
    read_exact(in, &value, sizeof(value));
    return value;
}

}  // namespace

WeightFile WeightFile::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[4];
    read_exact(in, magic, sizeof(magic));
    if (std::memcmp(magic, "OFMS", 4) != 0) throw std::runtime_error("bad magic");
    if (read_u32(in) != 1) throw std::runtime_error("unsupported format version");
    if (read_u32(in) != kTokenizerVersion) {
        throw std::runtime_error("model was trained with a different tokenizer");
    }
    const std::uint32_t count = read_u32(in);
    if (count > kMaxTensors) throw std::runtime_error("implausible tensor count");

    WeightFile file;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t name_len = read_u32(in);
        if (name_len == 0 || name_len > kMaxName) throw std::runtime_error("bad name length");
        std::string name(name_len, '\0');
        read_exact(in, name.data(), name_len);

        Tensor tensor;
        const std::uint32_t ndim = read_u32(in);
        if (ndim > kMaxDims) throw std::runtime_error("bad rank for " + name);
        std::uint64_t elements = 1;
        for (std::uint32_t d = 0; d < ndim; ++d) {
            const std::uint32_t dim = read_u32(in);
            if (dim == 0 || dim > kMaxElements) throw std::runtime_error("bad shape");
            tensor.shape.push_back(dim);
            elements *= dim;
            if (elements > kMaxElements) throw std::runtime_error("tensor too large: " + name);
        }
        tensor.data.resize(elements);
        read_exact(in, tensor.data.data(), elements * sizeof(float));
        file.tensors_.emplace(std::move(name), std::move(tensor));
    }
    return file;
}

const Tensor& WeightFile::get(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}

const Tensor& WeightFile::get(const std::string& name,
                              std::initializer_list<std::uint32_t> shape) const {
    const Tensor& tensor = get(name);
    if (tensor.shape != std::vector<std::uint32_t>(shape)) {
        throw std::runtime_error("unexpected shape for " + name);
    }
    return tensor;
}

}  // namespace ofm
