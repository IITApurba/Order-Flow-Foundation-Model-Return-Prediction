// ofm_replay: stream a capture through the engine.
//
//   ofm_replay --model student.ofms --messages day.ofmsg [--out preds.f32]
//   ofm_replay --model student.ofms --itch day.itch --symbol AAPL
//   ... --expect expected.f32   compare against PyTorch reference outputs
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "ofm/engine.hpp"
#include "ofm/itch.hpp"
#include "ofm/kernels.hpp"

namespace {

using Args = std::map<std::string, std::string>;

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
            throw std::runtime_error("expected --key value pairs");
        }
        args[key.substr(2)] = argv[i + 1];
    }
    return args;
}

template <typename T>
std::vector<T> read_records(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes % sizeof(T) != 0) throw std::runtime_error("size mismatch in " + path);
    std::vector<T> out(bytes / sizeof(T));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return out;
}

std::vector<ofm::Message> read_itch(const std::string& path, const std::string& symbol) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    ofm::ItchDecoder decoder(symbol);
    std::vector<ofm::Message> out;
    std::vector<std::uint8_t> payload;
    unsigned char prefix[2];
    while (in.read(reinterpret_cast<char*>(prefix), 2)) {
        const std::size_t length = (std::size_t{prefix[0]} << 8) | prefix[1];
        payload.resize(length);
        if (!in.read(reinterpret_cast<char*>(payload.data()),
                     static_cast<std::streamsize>(length))) {
            throw std::runtime_error("truncated ITCH frame");
        }
        if (const auto m = decoder.decode(payload.data(), length)) out.push_back(*m);
    }
    return out;
}

int run(const Args& args) {
    const auto require = [&](const char* key) -> const std::string& {
        const auto it = args.find(key);
        if (it == args.end()) throw std::runtime_error(std::string("missing --") + key);
        return it->second;
    };

    const ofm::Model model = ofm::Model::load(require("model"));
    const std::vector<ofm::Message> messages =
        args.count("itch") ? read_itch(require("itch"), require("symbol"))
                           : read_records<ofm::Message>(require("messages"));
    const std::int32_t tick = args.count("tick") ? std::stoi(args.at("tick")) : 100;
    if (tick <= 0) throw std::runtime_error("--tick must be positive");

    ofm::Engine engine(model, tick);
    ofm::LatencyHistogram latency;
    std::vector<float> predictions;
    predictions.reserve(messages.size());

    using Clock = std::chrono::steady_clock;
    for (const ofm::Message& m : messages) {
        const auto start = Clock::now();
        const auto prediction = engine.on_message(m);
        const auto stop = Clock::now();
        if (!prediction) continue;
        predictions.push_back(*prediction);
        latency.record(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count()));
    }

    std::printf("backend=%s params=%zu messages=%zu scored=%zu\n", ofm::kernels::backend(),
                model.parameter_count(), messages.size(), predictions.size());
    std::printf("latency us: mean=%.2f p50=%.2f p99=%.2f p99.9=%.2f\n", latency.mean_us(),
                latency.percentile_us(0.50), latency.percentile_us(0.99),
                latency.percentile_us(0.999));

    if (args.count("out")) {
        std::ofstream out(args.at("out"), std::ios::binary);
        out.write(reinterpret_cast<const char*>(predictions.data()),
                  static_cast<std::streamsize>(predictions.size() * sizeof(float)));
        if (!out) throw std::runtime_error("failed to write predictions");
    }

    if (args.count("expect")) {
        const auto expected = read_records<float>(args.at("expect"));
        if (expected.size() != predictions.size()) {
            std::printf("parity: FAIL (count %zu vs %zu)\n", predictions.size(), expected.size());
            return 1;
        }
        float worst = 0.0f;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            worst = std::max(worst, std::fabs(expected[i] - predictions[i]));
        }
        const bool ok = worst < 1e-3f;
        std::printf("parity: %s (max abs diff %.3g bps)\n", ok ? "OK" : "FAIL", worst);
        return ok ? 0 : 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_args(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ofm_replay: %s\n", error.what());
        return 2;
    }
}
