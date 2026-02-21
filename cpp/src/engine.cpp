#include "ofm/engine.hpp"

#include <algorithm>
#include <cmath>

namespace ofm {

Engine::Engine(const Model& model, std::int32_t tick)
    : model_(model),
      tokenizer_(tick),
      state_(model.make_state()),
      workspace_(model.make_workspace()) {}

std::optional<float> Engine::on_message(const Message& m) {
    const std::optional<Event> event = book_.apply(m);
    if (!event) return std::nullopt;
    return model_.step(tokenizer_.encode(*event), state_, workspace_);
}

void Engine::reset() {
    book_.clear();
    tokenizer_.reset();
    state_ = model_.make_state();
}

void LatencyHistogram::record(std::uint64_t nanos) {
    const std::size_t index = std::min<std::uint64_t>(nanos / kWidth, kBuckets - 1);
    ++buckets_[index];
    ++count_;
    total_ += nanos;
}

double LatencyHistogram::percentile_us(double q) const {
    if (count_ == 0) return 0.0;
    const auto target = static_cast<std::uint64_t>(std::ceil(q * static_cast<double>(count_)));
    std::uint64_t seen = 0;
    for (std::size_t i = 0; i < kBuckets; ++i) {
        seen += buckets_[i];
        if (seen >= target) return static_cast<double>((i + 1) * kWidth) / 1000.0;
    }
    return static_cast<double>(kBuckets * kWidth) / 1000.0;
}

double LatencyHistogram::mean_us() const {
    return count_ == 0 ? 0.0
                       : static_cast<double>(total_) / static_cast<double>(count_) / 1000.0;
}

}  // namespace ofm
