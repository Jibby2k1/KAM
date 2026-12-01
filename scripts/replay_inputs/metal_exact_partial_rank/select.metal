#include <metal_stdlib>
using namespace metal;

namespace {
enum : uint { tile_width = 1024u, take = 128u, threads_per_tile = 256u };

uint order_key(uint bits) {
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return bits ^ ((bits & 0x80000000u) != 0u ? 0xffffffffu : 0x80000000u);
}

bool before(uint2 a, uint2 b) {
    return a.x > b.x || (a.x == b.x && a.y < b.y);
}
}

kernel void select_tiles(device const uint* raw_scores [[buffer(0)]],
                         device uint2* winners [[buffer(1)]],
                         device const uint* config [[buffer(2)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint local [[thread_index_in_threadgroup]]) {
    const uint width = config[0];
    const uint tiles = config[1];
    const uint query = group / tiles;
    const uint offset = (group % tiles) * tile_width;
    threadgroup uint2 elements[tile_width];
    for (uint i = local; i < tile_width; i += threads_per_tile) {
        const uint row = offset + i;
        elements[i] = row < width ? uint2(order_key(raw_scores[query * width + row]), row)
                                  : uint2(0u, 0xffffffffu);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint span = 2u; span <= tile_width; span <<= 1u) {
        for (uint step = span >> 1u; step > 0u; step >>= 1u) {
            for (uint i = local; i < tile_width; i += threads_per_tile) {
                const uint peer = i ^ step;
                if (peer <= i) continue;
                const uint2 left = elements[i];
                const uint2 right = elements[peer];
                const bool forward = (i & span) == 0u;
                if (forward ? before(right, left) : before(left, right)) {
                    elements[i] = right;
                    elements[peer] = left;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (local < take) winners[group * take + local] = elements[local];
}

kernel void merge_tiles(device const uint2* input [[buffer(0)]],
                        device uint2* output [[buffer(1)]],
                        device const uint* config [[buffer(2)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint local [[thread_index_in_threadgroup]]) {
    const uint input_lists = config[0];
    const uint output_lists = config[1];
    const uint query = group / output_lists;
    const uint relative_group = (group % output_lists) * 2u;
    const uint a = (query * input_lists + relative_group) * take;
    const uint target = group * take;
    if (relative_group + 1u == input_lists) {
        if (local < take) output[target + local] = input[a + local];
        return;
    }
    const bool second = local >= take;
    const uint b = a + take;
    const uint own_index = local % take;
    const uint2 key = input[(second ? b : a) + own_index];
    const uint opposing = second ? a : b;
    uint low = 0u;
    uint high = take;
    while (low < high) {
        const uint mid = (low + high) >> 1u;
        const uint2 other = input[opposing + mid];
        // A precedes B for identical padding keys, assigning each output rank once.
        const bool other_first = second ? !before(key, other) : before(other, key);
        if (other_first) low = mid + 1u;
        else high = mid;
    }
    const uint rank = own_index + low;
    if (rank < take) output[target + rank] = key;
}
