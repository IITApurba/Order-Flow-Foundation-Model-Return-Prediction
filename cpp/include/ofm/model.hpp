// Streaming GRU student. One Model is shared; each symbol owns a State.
#pragma once

#include <array>
#include <cstddef>
#include <string>

#include "ofm/kernels.hpp"
#include "ofm/loader.hpp"
#include "ofm/tokenizer.hpp"

namespace ofm {

class Model {
public:
    struct State {
        AlignedBuffer hidden;
    };

    // Per-thread scratch space, so that step() never allocates.
    struct Workspace {
        AlignedBuffer x, gates, from_hidden, reset, update, cand, h_in, head;
    };

    static Model load(const std::string& path);

    State make_state() const;
    Workspace make_workspace() const;

    // Consumes one event and returns the predicted return in bps.
    float step(const Tokens& tokens, State& state, Workspace& ws) const;

    std::size_t hidden_size() const { return hidden_; }
    std::size_t parameter_count() const;

private:
    std::size_t embed_ = 0;
    std::size_t hidden_ = 0;
    std::size_t head_ = 0;
    std::array<Matrix, kFields> tables_;
    // GRU weights split by gate, so each product writes aligned output.
    std::array<Matrix, 3> w_input_;
    std::array<Matrix, 3> w_hidden_;
    std::array<AlignedBuffer, 3> b_input_;
    std::array<AlignedBuffer, 3> b_hidden_;
    Matrix w1_;
    AlignedBuffer b1_;
    AlignedBuffer w2_;
    float b2_ = 0.0f;
    float label_scale_ = 1.0f;
};

}  // namespace ofm
