// Wire types shared with src/orderflow/data/schema.py.
#pragma once

#include <cstdint>

namespace ofm {

enum class EventType : std::uint8_t {
    Add = 0,
    Cancel = 1,
    Delete = 2,
    Execute = 3,
    Replace = 4,
    Trade = 5,
};

enum class Side : std::uint8_t { Bid = 0, Ask = 1 };

// Matches MESSAGE_DTYPE byte for byte (little-endian hosts).
#pragma pack(push, 1)
struct Message {
    std::int64_t ts;
    std::uint64_t order_id;
    std::uint64_t new_order_id;
    std::int32_t price;
    std::int32_t qty;
    std::uint8_t etype;
    std::uint8_t side;
    std::uint8_t pad[2];
};
#pragma pack(pop)

static_assert(sizeof(Message) == 36, "Message must match MESSAGE_DTYPE");

inline constexpr std::int32_t kNoPrice = -1;

// An event with side and price resolved from the book.
struct Event {
    std::int64_t ts = 0;
    EventType type = EventType::Add;
    Side side = Side::Bid;
    std::int32_t price = 0;
    std::int32_t qty = 0;
    std::int32_t same_best = kNoPrice;   // before the event
    std::int32_t other_best = kNoPrice;  // before the event
};

}  // namespace ofm
