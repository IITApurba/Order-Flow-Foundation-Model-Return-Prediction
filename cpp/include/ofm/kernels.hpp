// Dense linear algebra and activations used by the student model.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace ofm {

inline constexpr std::size_t kAlign = 32;   // AVX2 register width in bytes
inline constexpr std::size_t kLanes = 8;    // floats per register

inline constexpr std::size_t padded(std::size_t n) {
    return (n + kLanes - 1) / kLanes * kLanes;
}

// Zero-initialised, 32-byte aligned float buffer with a padded length, so that
// kernels can run whole registers without a scalar tail.
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t n) { resize(n); }

    void resize(std::size_t n) {
        const std::size_t count = padded(n);
        float* raw = static_cast<float*>(std::aligned_alloc(kAlign, count * sizeof(float)));
        if (raw == nullptr) throw std::bad_alloc();
        std::memset(raw, 0, count * sizeof(float));
        data_.reset(raw);
        size_ = n;
    }

    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }
    std::size_t size() const { return size_; }
    float& operator[](std::size_t i) { return data_.get()[i]; }
    float operator[](std::size_t i) const { return data_.get()[i]; }

private:
    struct Free {
        void operator()(float* p) const { std::free(p); }
    };
    std::unique_ptr<float, Free> data_;
    std::size_t size_ = 0;
};

// Row-major matrix whose rows are padded to the register width.
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), stride_(padded(cols)), data_(rows * padded(cols)) {}

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t stride() const { return stride_; }
    float* row(std::size_t r) { return data_.data() + r * stride_; }
    const float* row(std::size_t r) const { return data_.data() + r * stride_; }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::size_t stride_ = 0;
    AlignedBuffer data_;
};

namespace kernels {

// y = A x + b. `x` must be aligned and zero-padded to a.stride().
void affine(const Matrix& a, const float* x, const float* b, float* y);

// y += x, over padded(n) elements.
void add_inplace(float* y, const float* x, std::size_t n);

// Elementwise activations over padded(n) elements. In-place use is allowed.
void sigmoid(const float* x, float* y, std::size_t n);
void tanh(const float* x, float* y, std::size_t n);
void relu(const float* x, float* y, std::size_t n);

// GRU gate mixing: h = (1 - z) * cand + z * h.
void gate_mix(const float* z, const float* cand, float* h, std::size_t n);

// out = a * b + c, elementwise.
void mul_add(const float* a, const float* b, const float* c, float* out, std::size_t n);

float dot(const float* a, const float* b, std::size_t n);

// Name of the compiled back end, for diagnostics.
const char* backend();

}  // namespace kernels
}  // namespace ofm
