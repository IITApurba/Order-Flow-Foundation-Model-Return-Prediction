// Minimal ITCH 5.0 decoder for a single symbol. Mirrors data/itch.py.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

#include "ofm/types.hpp"

namespace ofm {

class ItchDecoder {
public:
    explicit ItchDecoder(std::string symbol) : symbol_(std::move(symbol)) {}

    // `payload` is one frame without its length prefix.
    std::optional<Message> decode(const std::uint8_t* payload, std::size_t length);

private:
    std::string symbol_;
    int locate_ = -1;
    std::unordered_map<std::uint64_t, std::uint8_t> sides_;  // order ref -> side
};

}  // namespace ofm
