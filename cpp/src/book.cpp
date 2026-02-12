#include "ofm/book.hpp"

#include <algorithm>

namespace ofm {

OrderBook::OrderBook(std::size_t expected_orders) { orders_.reserve(expected_orders); }

std::int32_t OrderBook::best(Side side) const {
    if (side == Side::Bid) return bids_.empty() ? kNoPrice : bids_.begin()->first;
    return asks_.empty() ? kNoPrice : asks_.begin()->first;
}

std::int64_t OrderBook::level_qty(Side side, std::int32_t price) const {
    if (side == Side::Bid) {
        const auto it = bids_.find(price);
        return it == bids_.end() ? 0 : it->second;
    }
    const auto it = asks_.find(price);
    return it == asks_.end() ? 0 : it->second;
}

double OrderBook::mid() const {
    if (bids_.empty() || asks_.empty()) return 0.0;
    return (static_cast<double>(bids_.begin()->first) + asks_.begin()->first) / 20000.0;
}

void OrderBook::insert(std::uint64_t id, Side side, std::int32_t price, std::int32_t qty) {
    orders_[id] = Order{side, price, qty};
    if (side == Side::Bid) {
        bids_[price] += qty;
    } else {
        asks_[price] += qty;
    }
}

void OrderBook::reduce_level(Side side, std::int32_t price, std::int32_t qty) {
    const auto apply = [&](auto& levels) {
        const auto it = levels.find(price);
        if (it == levels.end()) return;
        it->second -= qty;
        if (it->second <= 0) levels.erase(it);
    };
    if (side == Side::Bid) {
        apply(bids_);
    } else {
        apply(asks_);
    }
}

void OrderBook::shrink(std::unordered_map<std::uint64_t, Order>::iterator it, std::int32_t qty) {
    Order& order = it->second;
    qty = std::min(qty, order.qty);
    order.qty -= qty;
    reduce_level(order.side, order.price, qty);
    if (order.qty == 0) orders_.erase(it);
}

std::optional<Event> OrderBook::apply(const Message& m) {
    const auto type = static_cast<EventType>(m.etype);
    Event event;
    event.ts = m.ts;
    event.type = type;

    const auto snapshot = [&](Side side) {
        event.side = side;
        event.same_best = best(side);
        event.other_best = best(side == Side::Bid ? Side::Ask : Side::Bid);
    };

    if (type == EventType::Add || type == EventType::Trade) {
        const auto side = static_cast<Side>(m.side);
        snapshot(side);
        event.price = m.price;
        event.qty = m.qty;
        if (type == EventType::Add) insert(m.order_id, side, m.price, m.qty);
        return event;
    }

    const auto it = orders_.find(m.order_id);
    if (it == orders_.end()) {
        ++unknown_refs_;
        return std::nullopt;
    }
    const Order order = it->second;  // copy: shrink may erase
    snapshot(order.side);
    event.price = order.price;

    switch (type) {
        case EventType::Cancel:
        case EventType::Execute:
            event.qty = std::min(m.qty, order.qty);
            shrink(it, event.qty);
            break;
        case EventType::Delete:
            event.qty = order.qty;
            shrink(it, order.qty);
            break;
        case EventType::Replace:
            event.price = m.price;
            event.qty = m.qty;
            shrink(it, order.qty);
            insert(m.new_order_id, order.side, m.price, m.qty);
            break;
        default:
            return std::nullopt;
    }
    return event;
}

void OrderBook::clear() {
    orders_.clear();
    bids_.clear();
    asks_.clear();
    unknown_refs_ = 0;
}

}  // namespace ofm
