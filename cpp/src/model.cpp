#include "ofm/model.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ofm {
namespace {

constexpr const char* kFieldNames[kFields] = {"etype", "side", "price", "size", "dt"};
enum Gate { kReset = 0, kUpdate = 1, kNew = 2 };

Matrix to_matrix(const float* source, std::size_t rows, std::size_t cols) {
    Matrix out(rows, cols);
    for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(out.row(r), source + r * cols, cols * sizeof(float));
    }
    return out;
}

AlignedBuffer to_buffer(const float* source, std::size_t n) {
    AlignedBuffer out(n);
    std::memcpy(out.data(), source, n * sizeof(float));
    return out;
}

}  // namespace

Model Model::load(const std::string& path) {
    const WeightFile file = WeightFile::load(path);
    Model m;

    const Tensor& first = file.get("embed.etype");
    if (first.shape.size() != 2) throw std::runtime_error("bad embedding rank");
    m.embed_ = first.shape[1];
    const Tensor& head1 = file.get("head.w1");
    if (head1.shape.size() != 2) throw std::runtime_error("bad head rank");
    m.head_ = head1.shape[0];
    m.hidden_ = head1.shape[1];

    const auto e = static_cast<std::uint32_t>(m.embed_);
    const auto h = static_cast<std::uint32_t>(m.hidden_);
    const auto k = static_cast<std::uint32_t>(m.head_);

    for (int f = 0; f < kFields; ++f) {
        const auto vocab = static_cast<std::uint32_t>(kVocab[f]);
        const Tensor& t = file.get(std::string("embed.") + kFieldNames[f], {vocab, e});
        m.tables_[f] = to_matrix(t.data.data(), vocab, e);
    }

    const Tensor& w_ih = file.get("gru.w_ih", {3 * h, e});
    const Tensor& w_hh = file.get("gru.w_hh", {3 * h, h});
    const Tensor& b_ih = file.get("gru.b_ih", {3 * h});
    const Tensor& b_hh = file.get("gru.b_hh", {3 * h});
    for (std::size_t g = 0; g < 3; ++g) {
        m.w_input_[g] = to_matrix(w_ih.data.data() + g * h * e, h, e);
        m.w_hidden_[g] = to_matrix(w_hh.data.data() + g * h * h, h, h);
        m.b_input_[g] = to_buffer(b_ih.data.data() + g * h, h);
        m.b_hidden_[g] = to_buffer(b_hh.data.data() + g * h, h);
    }

    m.w1_ = to_matrix(head1.data.data(), k, h);
    m.b1_ = to_buffer(file.get("head.b1", {k}).data.data(), k);
    m.w2_ = to_buffer(file.get("head.w2", {1, k}).data.data(), k);
    m.b2_ = file.get("head.b2", {1}).data[0];
    m.label_scale_ = file.get("label_scale", {1}).data[0];
    return m;
}

Model::State Model::make_state() const { return State{AlignedBuffer(hidden_)}; }

Model::Workspace Model::make_workspace() const {
    return Workspace{AlignedBuffer(embed_),  AlignedBuffer(hidden_), AlignedBuffer(hidden_),
                     AlignedBuffer(hidden_), AlignedBuffer(hidden_), AlignedBuffer(hidden_),
                     AlignedBuffer(hidden_), AlignedBuffer(head_)};
}

float Model::step(const Tokens& tokens, State& state, Workspace& ws) const {
    const std::size_t h = hidden_;
    float* hidden = state.hidden.data();

    // Embedding: sum of one row per field.
    std::memcpy(ws.x.data(), tables_[0].row(tokens[0]), padded(embed_) * sizeof(float));
    for (int f = 1; f < kFields; ++f) {
        kernels::add_inplace(ws.x.data(), tables_[f].row(tokens[f]), embed_);
    }

    const auto gate = [&](int g, float* out) {
        kernels::affine(w_input_[g], ws.x.data(), b_input_[g].data(), ws.gates.data());
        kernels::affine(w_hidden_[g], hidden, b_hidden_[g].data(), ws.from_hidden.data());
        kernels::add_inplace(ws.gates.data(), ws.from_hidden.data(), h);
        kernels::sigmoid(ws.gates.data(), out, h);
    };
    gate(kReset, ws.reset.data());
    gate(kUpdate, ws.update.data());

    // Candidate: tanh(W_in x + b_in + r * (W_hn h + b_hn)).
    kernels::affine(w_input_[kNew], ws.x.data(), b_input_[kNew].data(), ws.gates.data());
    kernels::affine(w_hidden_[kNew], hidden, b_hidden_[kNew].data(), ws.from_hidden.data());
    kernels::mul_add(ws.reset.data(), ws.from_hidden.data(), ws.gates.data(), ws.h_in.data(), h);
    kernels::tanh(ws.h_in.data(), ws.cand.data(), h);

    kernels::gate_mix(ws.update.data(), ws.cand.data(), hidden, h);

    kernels::affine(w1_, hidden, b1_.data(), ws.head.data());
    kernels::relu(ws.head.data(), ws.head.data(), head_);
    // Padding lanes of w2_ are zero, so they contribute nothing to the dot.
    return (kernels::dot(w2_.data(), ws.head.data(), head_) + b2_) * label_scale_;
}

std::size_t Model::parameter_count() const {
    std::size_t total = 0;
    for (const Matrix& t : tables_) total += t.rows() * t.cols();
    total += 3 * hidden_ * (embed_ + hidden_ + 2);
    total += head_ * (hidden_ + 1) + head_ + 1;
    return total;
}

}  // namespace ofm
