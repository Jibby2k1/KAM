#include "probe_host.hpp"

#include <iomanip>
#include <iostream>

int main() {
    constexpr int width = 48;
    e323::word fingerprint = 14695981039346656037ULL;
    for (int i = 0; i < e323::case_count; ++i) {
        const auto expected = e323::host_case(width, i);
        fingerprint = e323::mix_words(e323::mix_words(fingerprint, expected.first), expected.second);
    }
    std::cout << std::hex << std::setw(16) << std::setfill('0') << fingerprint << '\n';
}
