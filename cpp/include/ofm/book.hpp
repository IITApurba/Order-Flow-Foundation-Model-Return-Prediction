// Level-3 order book. Mirrors src/orderflow/data/book.py.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>

#include "ofm/types.hpp"

namespace ofm {

class OrderBook {
public:
    explicit OrderBook(std::size_t expected_orders = 1 << 16);

    // Applies a message. Empty if it references an unknown order.
    std::optional<Event> apply(const Message& m);

    std::int32_t best(Side side) const;  // kNoPrice when empty
    std::int64_t level_qty(Side side, std::int32_t price) const;
    double mid() const;                  // 0 when one side is empty
    std::size_t live_orders() const { return orders_.size(); }
    std::uint64_t unknown_refs() const { return unknown_refs_; }
    void clear();

private:
    struct Order {
        Side side;
        std::int32_t price;
        std::int32_t qty;
    };

    void insert(std::uint64_t id, Side side, std::int32_t price, std::int32_t qty);
    void reduce_level(Side side, std::int32_t price, std::int32_t qty);
    void shrink(std::unordered_map<std::uint64_t, Order>::iterator it, std::int32_t qty);

    std::unordered_map<std::uint64_t, Order> orders_;
    std::map<std::int32_t, std::int64_t, std::greater<>> bids_;  // best first
    std::map<std::int32_t, std::int64_t> asks_;                  // best first
    std::uint64_t unknown_refs_ = 0;
};

}  // namespace ofm
