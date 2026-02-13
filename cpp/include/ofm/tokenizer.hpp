// Integer-only tokeniser, bit-identical to src/orderflow/data/tokenizer.py.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>

#include "ofm/types.hpp"

namespace ofm {

inline constexpr std::uint32_t kTokenizerVersion = 1;
inline constexpr int kFields = 5;
inline constexpr int kPriceExact = 8;
inline constexpr int kPriceOctaves = 8;
inline constexpr int kPriceHalf = kPriceExact + kPriceOctaves;
inline constexpr std::array<int, kFields> kVocab = {6, 2, 2 * kPriceHalf + 1, 32, 48};

using Tokens = std::array<std::uint8_t, kFields>;

inline int price_bucket(std::int64_t offset_ticks) {
    const std::uint64_t magnitude = static_cast<std::uint64_t>(std::llabs(offset_ticks));
    int bucket;
    if (magnitude <= kPriceExact) {
        bucket = static_cast<int>(magnitude);
    } else {
        const int octave = static_cast<int>(std::bit_width((magnitude - 1) / kPriceExact));
        bucket = kPriceExact + std::min(kPriceOctaves, octave);
    }
    return offset_ticks < 0 ? kPriceHalf - bucket : kPriceHalf + bucket;
}

inline int size_bucket(std::int64_t qty) {
    if (qty <= 0) return 0;
    const auto q = static_cast<std::uint64_t>(qty);  // qty is int32, q*q fits
    return std::min(kVocab[3] - 1, static_cast<int>(std::bit_width(q * q)));
}

inline int dt_bucket(std::int64_t delta_ns) {
    if (delta_ns <= 0) return 0;
    return std::min(kVocab[4] - 1,
                    static_cast<int>(std::bit_width(static_cast<std::uint64_t>(delta_ns))));
}

inline std::int64_t price_offset_ticks(const Event& e, std::int32_t tick) {
    const std::int32_t reference = e.same_best != kNoPrice ? e.same_best : e.other_best;
    if (reference == kNoPrice) return 0;
    const std::int64_t diff = e.side == Side::Bid
                                  ? static_cast<std::int64_t>(reference) - e.price
                                  : static_cast<std::int64_t>(e.price) - reference;
    return diff / tick;  // C++ division truncates toward zero, as required
}

class Tokenizer {
public:
    explicit Tokenizer(std::int32_t tick) : tick_(tick) {}

    Tokens encode(const Event& e) {
        const std::int64_t delta = has_last_ ? e.ts - last_ts_ : 0;
        last_ts_ = e.ts;
        has_last_ = true;
        return {static_cast<std::uint8_t>(e.type), static_cast<std::uint8_t>(e.side),
                static_cast<std::uint8_t>(price_bucket(price_offset_ticks(e, tick_))),
                static_cast<std::uint8_t>(size_bucket(e.qty)),
                static_cast<std::uint8_t>(dt_bucket(delta))};
    }

    void reset() { has_last_ = false; }

private:
    std::int32_t tick_;
    std::int64_t last_ts_ = 0;
    bool has_last_ = false;
};

}  // namespace ofm
