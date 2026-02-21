// Per-symbol pipeline: message -> book -> tokens -> prediction.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ofm/book.hpp"
#include "ofm/model.hpp"
#include "ofm/tokenizer.hpp"

namespace ofm {

class Engine {
public:
    // `model` must outlive the engine. `tick` is in price units (100 = 0.01).
    Engine(const Model& model, std::int32_t tick);

    // Empty when the message cannot be resolved against the book.
    std::optional<float> on_message(const Message& m);

    // Start of a new session: clears book, clock and model state.
    void reset();

    const OrderBook& book() const { return book_; }

private:
    const Model& model_;
    OrderBook book_;
    Tokenizer tokenizer_;
    Model::State state_;
    Model::Workspace workspace_;
};

// Fixed-bucket histogram of per-event latency with 100 ns resolution.
class LatencyHistogram {
public:
    void record(std::uint64_t nanos);
    double percentile_us(double q) const;
    double mean_us() const;
    std::uint64_t count() const { return count_; }

private:
    static constexpr std::size_t kBuckets = 10000;  // up to 1 ms
    static constexpr std::uint64_t kWidth = 100;
    std::vector<std::uint64_t> buckets_ = std::vector<std::uint64_t>(kBuckets, 0);
    std::uint64_t count_ = 0;
    std::uint64_t total_ = 0;
};

}  // namespace ofm
