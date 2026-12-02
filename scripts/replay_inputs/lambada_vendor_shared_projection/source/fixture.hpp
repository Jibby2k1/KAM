#ifndef E218_FIXTURE_HPP
#define E218_FIXTURE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace e218 {

using Word = std::uint16_t;
inline constexpr int k = 4096;
inline constexpr int compact_m = 160;
inline constexpr int wide_m = 256;
inline constexpr int group_rows = 40;
inline constexpr int wide_group_rows = 64;
inline constexpr int warm = 8;
inline constexpr int repeats = 3;
inline constexpr int heuristic_count = 24;
inline constexpr int timing_rounds = 12;
inline constexpr int timed_calls = 24;
inline constexpr std::size_t workspace_bytes = 32U * 1024U * 1024U;
inline constexpr std::array<std::uint64_t,3> seeds{2181909,2181913,2181917};

enum class Lane : unsigned { compact, prefix, shifted };

inline constexpr std::array<Lane,3> lanes{Lane::compact,Lane::prefix,Lane::shifted};

inline const char* lane_name(Lane lane) {
    switch (lane) {
    case Lane::compact: return "compact";
    case Lane::prefix: return "wide_prefix";
    case Lane::shifted: return "wide_shifted";
    }
    throw std::invalid_argument("unknown lane");
}

inline int rows(Lane lane) {
    return lane == Lane::compact ? compact_m : wide_m;
}

inline int live_at(Lane lane, int compact_index) {
    if (compact_index < 0 || compact_index >= compact_m) {
        throw std::out_of_range("invalid compact index");
    }
    if (lane != Lane::shifted) return compact_index;
    return (compact_index / group_rows) * wide_group_rows
         + (wide_group_rows - group_rows) + compact_index % group_rows;
}

inline void require(bool present, const char* reason) {
    if (!present) throw std::runtime_error(reason);
}

inline std::uint32_t bits_of(float x) {
    std::uint32_t w = 0;
    static_assert(sizeof(w) == sizeof(x));
    static_assert(std::numeric_limits<float>::is_iec559);
    std::memcpy(&w, &x, sizeof(w));
    return w;
}

inline Word bf16(float x) {
    auto w = bits_of(x);
    require((w & 0x7f800000U) != 0x7f800000U, "cannot encode nonfinite fixture");
    return static_cast<Word>((w + 0x7fffU + ((w >> 16U) & 1U)) >> 16U);
}

inline float as_float(Word v) {
    auto w = static_cast<std::uint32_t>(v) << 16U;
    float f = 0;
    std::memcpy(&f, &w, sizeof(f));
    return f;
}

inline bool finite(Word v) {
    return (v & 0x7f80U) != 0x7f80U;
}

inline std::size_t index(int i, int width, int j = 0) {
    return static_cast<std::size_t>(i) * static_cast<std::size_t>(width) + static_cast<unsigned>(j);
}

inline std::uint64_t fnv(std::uint64_t hash, unsigned byte) {
    return (hash ^ byte) * UINT64_C(1099511628211);
}

inline std::uint64_t digest_words(const std::vector<Word>& words) {
    auto hash = UINT64_C(14695981039346656037);
    for (Word w : words) {
        hash = fnv(hash, w & 0xffU);
        hash = fnv(hash, w >> 8U);
    }
    return hash;
}

struct SplitMix {
    std::uint64_t value;
    std::uint64_t next() {
        auto z = (value += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27U)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31U);
    }
};

inline Word sample(SplitMix& rng) {
    const auto v = rng.next();
    const int raw = static_cast<int>(v & 0x3ffU) - 512;
    const int exp = static_cast<int>((v >> 10U) % 13U) - 16;
    return bf16(std::ldexp(static_cast<float>(raw), exp));
}

inline int exact_x(int row, int col) { return (17 * col + 19 * row + (col / 7)) % 31 - 15; }

inline int exact_w(int row, int col) { return (11 * col + 23 * row + (col / 13)) % 27 - 13; }

inline Word exact_expected(int row, int col) {
    int sum = 0;
    for (int j = 0; j < k; ++j) sum += exact_x(row,j) * exact_w(col,j);
    return bf16(static_cast<float>(sum) / 1024.0F);
}

inline std::vector<Word> gather(const std::vector<Word>& physical, Lane lane, int width) {
    require(physical.size() == index(rows(lane),width), "physical crop size differs");
    std::vector<Word> live(index(compact_m,width));
    for (int i = 0; i < compact_m; ++i) {
        std::copy_n(physical.begin() + index(live_at(lane,i),width), width, live.begin() + index(i,width));
    }
    return live;
}

inline std::size_t nonzero_dead(const std::vector<Word>& physical, Lane lane, int width) {
    require(physical.size() == index(rows(lane),width), "wrong dead-row shape");
    std::array<bool,wide_m> live{};
    for (int i = 0; i < compact_m; ++i) live[static_cast<unsigned>(live_at(lane,i))] = true;
    std::size_t total = 0;
    for (int i = 0; i < rows(lane); ++i) {
        if (!live[static_cast<unsigned>(i)]) {
            for (int j = 0; j < width; ++j) total += (physical[index(i,width,j)] & 0x7fffU) != 0;
        }
    }
    return total;
}

inline std::size_t different(const std::vector<Word>& a, const std::vector<Word>& b) {
    require(a.size() == b.size(), "bit comparison dimensions differ");
    std::size_t count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) count += a[i] != b[i];
    return count;
}

struct Sample {
    int row;
    int col;
    double exact_value;
};

struct Fixture {
    std::uint64_t seed;
    int n;
    std::array<std::vector<Word>,3> input;
    std::vector<Word> weight;
    std::vector<Sample> floating_reference;
};

inline Fixture fixture(std::uint64_t seed, int n) {
    require(n == 1024 || n == 6144, "unregistered projection width");
    Fixture f{seed,n,{},std::vector<Word>(index(n,k)),{}};
    auto& x = f.input[0];
    x.resize(index(compact_m,k));
    SplitMix input_rng{seed};
    SplitMix weight_rng{seed ^ UINT64_C(0x49df5614031234e1)};
    for (auto& v : x) v = sample(input_rng);
    for (auto& v : f.weight) v = sample(weight_rng);
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < k; ++j) {
            x[index(r,k,j)] = bf16(static_cast<float>(exact_x(r,j)) / 32.0F);
            f.weight[index(r,k,j)] = bf16(static_cast<float>(exact_w(r,j)) / 32.0F);
        }
    }
    for (Lane lane : {Lane::prefix,Lane::shifted}) {
        auto& dst = f.input[static_cast<unsigned>(lane)];
        dst.resize(index(rows(lane),k),0);
        for (int r = 0; r < compact_m; ++r) {
            std::copy_n(x.begin() + index(r,k), k, dst.begin() + index(live_at(lane,r),k));
        }
    }
    for (int i = 0; i < 20; ++i) {
        const int row = 4 + (31*i+11) % (compact_m-4);
        const int col = 4 + (89*i+47) % (n-4);
        double exact = 0;
        for (int j = 0; j < k; ++j) {
            exact += static_cast<double>(as_float(x[index(row,k,j)]))
                   * static_cast<double>(as_float(f.weight[index(col,k,j)]));
        }
        f.floating_reference.push_back({row,col,exact});
    }
    for (Lane lane : lanes) {
        const auto& physical = f.input[static_cast<unsigned>(lane)];
        require(gather(physical,lane,k) == x && nonzero_dead(physical,lane,k) == 0,
                "live input crop or zero dead rows differ");
    }
    return f;
}

struct Integrity {
    std::size_t exact_fail = 0;
    std::size_t reference_fail = 0;
    std::size_t nonfinite = 0;
    std::size_t dead = 0;
};

inline Integrity integrity(const Fixture& f, Lane lane, const std::vector<Word>& physical,
                           const std::vector<Word>& cropped) {
    require(cropped.size() == index(compact_m,f.n), "unexpected cropped output size");
    Integrity q{};
    q.dead = nonzero_dead(physical,lane,f.n);
    for (Word word : cropped) q.nonfinite += !finite(word);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) q.exact_fail += cropped[index(i,f.n,j)] != exact_expected(i,j);
    }
    for (const auto& test : f.floating_reference) {
        const double got = as_float(cropped[index(test.row,f.n,test.col)]);
        const double tolerance = .008 * std::abs(test.exact_value) + .0025;
        q.reference_fail += !(std::abs(got-test.exact_value) <= tolerance);
    }
    return q;
}

}  // namespace e218

#endif
