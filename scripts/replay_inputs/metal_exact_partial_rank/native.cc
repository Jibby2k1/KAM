#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr std::size_t take = 128;

struct Key {
    std::uint32_t score;
    std::uint32_t index;
};

std::uint32_t order_key(float score) {
    std::uint32_t bits;
    std::memcpy(&bits, &score, sizeof bits);
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return bits ^ ((bits & 0x80000000u) != 0u ? 0xffffffffu : 0x80000000u);
}

bool before(Key a, Key b) {
    return a.score > b.score || (a.score == b.score && a.index < b.index);
}

void select_row(const float* scores, std::size_t width, std::uint32_t* scratch, std::uint32_t* out) {
    const auto probe = order_key(scores[0]);
    if (probe == order_key(scores[width / 2]) && probe == order_key(scores[width - 1]) &&
        std::all_of(scores, scores + width, [probe](float score) { return order_key(score) == probe; })) {
        for (std::size_t i = 0; i < take; ++i) out[i] = static_cast<std::uint32_t>(i);
        return;
    }
    for (std::size_t i = 0; i < width; ++i) scratch[i] = order_key(scores[i]);
    const auto cutoff_position = scratch + width - take;
    std::nth_element(scratch, cutoff_position, scratch + width);
    const auto cutoff = *cutoff_position;
    std::array<Key, take> chosen;
    std::array<std::uint32_t, take> tied;
    std::size_t count = 0;
    std::size_t ties = 0;
    for (std::uint32_t i = 0; i < width; ++i) {
        const auto score = order_key(scores[i]);
        if (score > cutoff) chosen[count++] = Key{score, i};
        if (score == cutoff && ties < take) tied[ties++] = i;
    }
    for (std::size_t i = 0; count < take; ++i) chosen[count++] = Key{cutoff, tied[i]};
    std::sort(chosen.begin(), chosen.end(), before);
    for (std::size_t i = 0; i < take; ++i) out[i] = chosen[i].index;
}

struct HeapNode {
    Key key;
    std::uint32_t offset;
};

bool lower_priority(HeapNode a, HeapNode b) {
    return before(b.key, a.key);
}

Key load_entry(const std::uint32_t* values, std::size_t index) {
    return Key{values[index * 2], values[index * 2 + 1]};
}
}

extern "C" void native_top128(const float* scores, std::size_t width, std::size_t queries,
                              std::uint32_t* scratch, std::uint32_t* out) {
    for (std::size_t q = 0; q < queries; ++q) select_row(scores + q * width, width, scratch, out + q * take);
}

extern "C" int merge_top128(const std::uint32_t* candidates, std::size_t lists, std::size_t queries,
                            std::uint32_t* output) {
    std::vector<HeapNode> storage(lists);
    auto* heap = storage.data();
    for (std::size_t q = 0; q < queries; ++q) {
        const auto* values = candidates + q * lists * take * 2;
        for (std::size_t i = 0; i < lists; ++i) {
            const auto offset = static_cast<std::uint32_t>(i * take);
            heap[i] = HeapNode{load_entry(values, offset), offset};
        }
        auto* end = heap + lists;
        std::make_heap(heap, end, lower_priority);
        for (std::size_t i = 0; i < take; ++i) {
            if (end == heap) return 0;
            std::pop_heap(heap, end, lower_priority);
            const auto best = *--end;
            if (best.key.score == 0) return 0;
            output[q * take + i] = best.key.index;
            const auto next = best.offset + 1;
            if (next % take != 0) {
                const auto key = load_entry(values, next);
                if (key.score != 0) {
                    *end++ = HeapNode{key, next};
                    std::push_heap(heap, end, lower_priority);
                }
            }
        }
    }
    return 1;
}
