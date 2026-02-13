#include "ofm/kernels.hpp"

#include <cmath>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define OFM_AVX2 1
#endif

namespace ofm::kernels {

#ifdef OFM_AVX2

namespace {

// Horizontal sum of the eight lanes.
inline float hsum(__m256 v) {
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    __m128 shuffled = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuffled);
    shuffled = _mm_movehl_ps(shuffled, sums);
    sums = _mm_add_ss(sums, shuffled);
    return _mm_cvtss_f32(sums);
}

// exp(x) by range reduction x = k ln2 + r and a degree-6 polynomial for e^r.
// Relative error is around 1e-7 on the clamped range.
inline __m256 exp_ps(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(87.0f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 inv_ln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, ln2_hi, x);
    r = _mm256_fnmadd_ps(k, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i exponent = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    exponent = _mm256_slli_epi32(exponent, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(exponent));
}

inline __m256 sigmoid_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 e = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(one, _mm256_add_ps(one, e));
}

}  // namespace

// Four rows are processed together so each load of x is reused four times.
void affine(const Matrix& a, const float* x, const float* b, float* y) {
    const std::size_t stride = a.stride();
    std::size_t r = 0;
    for (; r + 4 <= a.rows(); r += 4) {
        const float* r0 = a.row(r);
        const float* r1 = a.row(r + 1);
        const float* r2 = a.row(r + 2);
        const float* r3 = a.row(r + 3);
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        for (std::size_t c = 0; c < stride; c += kLanes) {
            const __m256 v = _mm256_load_ps(x + c);
            s0 = _mm256_fmadd_ps(_mm256_load_ps(r0 + c), v, s0);
            s1 = _mm256_fmadd_ps(_mm256_load_ps(r1 + c), v, s1);
            s2 = _mm256_fmadd_ps(_mm256_load_ps(r2 + c), v, s2);
            s3 = _mm256_fmadd_ps(_mm256_load_ps(r3 + c), v, s3);
        }
        y[r] = hsum(s0) + b[r];
        y[r + 1] = hsum(s1) + b[r + 1];
        y[r + 2] = hsum(s2) + b[r + 2];
        y[r + 3] = hsum(s3) + b[r + 3];
    }
    for (; r < a.rows(); ++r) y[r] = dot(a.row(r), x, a.cols()) + b[r];
}

float dot(const float* a, const float* b, std::size_t n) {
    __m256 sum = _mm256_setzero_ps();
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        sum = _mm256_fmadd_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i), sum);
    }
    return hsum(sum);
}

void add_inplace(float* y, const float* x, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        _mm256_store_ps(y + i, _mm256_add_ps(_mm256_load_ps(y + i), _mm256_load_ps(x + i)));
    }
}

void sigmoid(const float* x, float* y, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        _mm256_store_ps(y + i, sigmoid_ps(_mm256_load_ps(x + i)));
    }
}

void tanh(const float* x, float* y, std::size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        const __m256 s = sigmoid_ps(_mm256_mul_ps(two, _mm256_load_ps(x + i)));
        _mm256_store_ps(y + i, _mm256_fmsub_ps(two, s, one));
    }
}

void relu(const float* x, float* y, std::size_t n) {
    const __m256 zero = _mm256_setzero_ps();
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        _mm256_store_ps(y + i, _mm256_max_ps(zero, _mm256_load_ps(x + i)));
    }
}

void gate_mix(const float* z, const float* cand, float* h, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        const __m256 c = _mm256_load_ps(cand + i);
        const __m256 diff = _mm256_sub_ps(_mm256_load_ps(h + i), c);
        _mm256_store_ps(h + i, _mm256_fmadd_ps(_mm256_load_ps(z + i), diff, c));
    }
}

void mul_add(const float* a, const float* b, const float* c, float* out, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        _mm256_store_ps(out + i, _mm256_fmadd_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i),
                                                 _mm256_load_ps(c + i)));
    }
}

const char* backend() { return "avx2"; }

#else  // portable path, left to the compiler's auto-vectoriser

float dot(const float* a, const float* b, std::size_t n) {
    float lanes[kLanes] = {};
    for (std::size_t i = 0; i < padded(n); i += kLanes) {
        for (std::size_t k = 0; k < kLanes; ++k) lanes[k] += a[i + k] * b[i + k];
    }
    float sum = 0.0f;
    for (float v : lanes) sum += v;
    return sum;
}

void affine(const Matrix& a, const float* x, const float* b, float* y) {
    for (std::size_t r = 0; r < a.rows(); ++r) y[r] = dot(a.row(r), x, a.cols()) + b[r];
}

void add_inplace(float* y, const float* x, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); ++i) y[i] += x[i];
}

void sigmoid(const float* x, float* y, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); ++i) y[i] = 1.0f / (1.0f + std::exp(-x[i]));
}

void tanh(const float* x, float* y, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); ++i) y[i] = std::tanh(x[i]);
}

void relu(const float* x, float* y, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); ++i) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

void gate_mix(const float* z, const float* cand, float* h, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); ++i) h[i] = cand[i] + z[i] * (h[i] - cand[i]);
}

void mul_add(const float* a, const float* b, const float* c, float* out, std::size_t n) {
    for (std::size_t i = 0; i < padded(n); ++i) out[i] = a[i] * b[i] + c[i];
}

const char* backend() { return "scalar"; }

#endif

}  // namespace ofm::kernels
