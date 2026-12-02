#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace e323 {
constexpr int batch = 64;
constexpr int threads = 128;
constexpr int case_count = 8;
constexpr int warmup = 32;
constexpr int timing_blocks = 7;
constexpr int timing_replays = 128;
constexpr std::uint64_t salt_a = 0x0000002301000011ULL;
constexpr std::uint64_t salt_b = 0x0000002302000013ULL;

using word = std::uint64_t;

inline word input_word(int width, int which, int i) {
    return (static_cast<word>(i + 1) * 1151u + static_cast<word>(width + 1) * 313u +
            static_cast<word>(which + 1) * 9209u) ^ static_cast<word>((i % 19) * (which + 23));
}
inline word label_word(int width, int which, int i) {
    return static_cast<word>((i + 5) * 1291 + (which + 7) * 2287 + width * 187)
           ^ static_cast<word>(i * i + which * 451);
}
struct HostCase {
    std::vector<word> inputs, labels, first, second;
};
inline HostCase host_case(int width, int which) {
    const int n = batch * width;
    HostCase h{std::vector<word>(n),std::vector<word>(batch),std::vector<word>(n),std::vector<word>(batch)};
    for (int i = 0; i < n; ++i) h.inputs[i] = input_word(width,which,i);
    for (int i = 0; i < batch; ++i) h.labels[i] = label_word(width,which,i);
    for (int i = 0; i < n; ++i) h.first[i] = (h.inputs[i] ^ salt_a) + 3u * h.labels[i % batch];
    for (int i = 0; i < batch; ++i) h.second[i] = (h.labels[i] ^ salt_b) + 3u * h.first[i];
    return h;
}
inline word mix_words(word state, const std::vector<word>& values) {
    for (const auto x : values) {
        for (unsigned offset = 0; offset < 64; offset += 8) {
            state = (state ^ ((x >> offset) & 255u)) * 1099511628211ULL;
        }
    }
    return state;
}
}  // namespace e323
