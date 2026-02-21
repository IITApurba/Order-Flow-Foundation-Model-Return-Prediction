#include "ofm/itch.hpp"

namespace ofm {
namespace {

std::uint64_t big_endian(const std::uint8_t* p, int bytes) {
    std::uint64_t value = 0;
    for (int i = 0; i < bytes; ++i) value = (value << 8) | p[i];
    return value;
}

// Minimum payload size for each handled message type; 0 = ignored.
std::size_t required_length(char kind) {
    switch (kind) {
        case 'R': return 19;
        case 'A': return 36;
        case 'F': return 40;
        case 'E': return 31;
        case 'C': return 36;
        case 'X': return 23;
        case 'D': return 19;
        case 'U': return 35;
        case 'P': return 44;
        default: return 0;
    }
}

}  // namespace

std::optional<Message> ItchDecoder::decode(const std::uint8_t* p, std::size_t length) {
    if (length == 0) return std::nullopt;
    const char kind = static_cast<char>(p[0]);
    const std::size_t need = required_length(kind);
    if (need == 0 || length < need) return std::nullopt;

    const int locate = static_cast<int>(big_endian(p + 1, 2));
    if (kind == 'R') {
        std::string name(reinterpret_cast<const char*>(p + 11), 8);
        name.erase(name.find_last_not_of(' ') + 1);
        if (name == symbol_) locate_ = locate;
        return std::nullopt;
    }
    if (locate != locate_) return std::nullopt;

    Message m{};
    m.ts = static_cast<std::int64_t>(big_endian(p + 5, 6));
    m.order_id = big_endian(p + 11, 8);

    const auto resolve_side = [&](std::uint64_t ref) -> bool {
        const auto it = sides_.find(ref);
        if (it == sides_.end()) return false;
        m.side = it->second;
        return true;
    };
    const auto set_type = [&](EventType type) { m.etype = static_cast<std::uint8_t>(type); };

    switch (kind) {
        case 'A':
        case 'F':
            set_type(EventType::Add);
            m.side = p[19] == 'B' ? 0 : 1;
            m.qty = static_cast<std::int32_t>(big_endian(p + 20, 4));
            m.price = static_cast<std::int32_t>(big_endian(p + 32, 4));
            sides_[m.order_id] = m.side;
            break;
        case 'E':
        case 'C':
            set_type(EventType::Execute);
            if (!resolve_side(m.order_id)) return std::nullopt;
            m.qty = static_cast<std::int32_t>(big_endian(p + 19, 4));
            break;
        case 'X':
            set_type(EventType::Cancel);
            if (!resolve_side(m.order_id)) return std::nullopt;
            m.qty = static_cast<std::int32_t>(big_endian(p + 19, 4));
            break;
        case 'D':
            set_type(EventType::Delete);
            if (!resolve_side(m.order_id)) return std::nullopt;
            sides_.erase(m.order_id);
            break;
        case 'U':
            set_type(EventType::Replace);
            if (!resolve_side(m.order_id)) return std::nullopt;
            m.new_order_id = big_endian(p + 19, 8);
            m.qty = static_cast<std::int32_t>(big_endian(p + 27, 4));
            m.price = static_cast<std::int32_t>(big_endian(p + 31, 4));
            sides_.erase(m.order_id);
            sides_[m.new_order_id] = m.side;
            break;
        case 'P':
            set_type(EventType::Trade);
            m.side = p[19] == 'B' ? 0 : 1;
            m.qty = static_cast<std::int32_t>(big_endian(p + 20, 4));
            m.price = static_cast<std::int32_t>(big_endian(p + 32, 4));
            break;
        default:
            return std::nullopt;
    }
    return m;
}

}  // namespace ofm
