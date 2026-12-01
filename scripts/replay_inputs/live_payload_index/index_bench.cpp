#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct History {
    std::vector<int> payload;
    std::vector<std::vector<int>> releases;
};

using Witnesses = std::vector<int>;
using Route = Witnesses (*)(const History&);

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Witnesses scan(const History& history) {
    Witnesses first(history.payload.size(), -1);
    std::vector<unsigned char> visible(history.payload.size());
    for (int time = 0; time < static_cast<int>(history.releases.size()); ++time) {
        for (const int i : history.releases[time]) {
            visible[i] = 1;
        }
        int earlier = -1;
        for (int i = 0; i < static_cast<int>(visible.size()); ++i) {
            if (visible[i]) {
                if (first[i] < 0 && (earlier < 0 || history.payload[i] != history.payload[earlier])) {
                    first[i] = time;
                }
                earlier = i;
            }
        }
    }
    return first;
}

void mark(Witnesses& first, const History& history, int before, int index, int time) {
    if (first[index] < 0 && (before < 0 || history.payload[index] != history.payload[before])) {
        first[index] = time;
    }
}

Witnesses ordered(const History& history) {
    Witnesses first(history.payload.size(), -1);
    std::set<int> visible;
    std::vector<std::set<int>::const_iterator> added;
    for (int time = 0; time < static_cast<int>(history.releases.size()); ++time) {
        added.clear();
        for (const int i : history.releases[time]) {
            added.push_back(visible.insert(i).first);
        }
        for (auto row : added) {
            const int before = row == visible.begin() ? -1 : *std::prev(row);
            mark(first, history, before, *row, time);
            const auto after = std::next(row);
            if (after != visible.end()) {
                mark(first, history, *row, *after, time);
            }
        }
    }
    return first;
}

class Fenwick {
public:
    explicit Fenwick(int count) : counts_(count + 1), width_(count), highest_bit_(1) {
        while (highest_bit_ <= width_ / 2) {
            highest_bit_ <<= 1;
        }
    }

    void insert(int position) {
        for (int i = position + 1; i <= width_; i += i & -i) {
            ++counts_[i];
        }
        ++size_;
    }

    int rank(int position) const {
        int result = 0;
        for (int i = position + 1; i > 0; i -= i & -i) {
            result += counts_[i];
        }
        return result;
    }

    int select(int rank_one_based) const {
        int position = 0;
        for (int bit = highest_bit_; bit > 0; bit >>= 1) {
            int trial = position + bit;
            if (trial <= width_ && counts_[trial] < rank_one_based) {
                position = trial;
                rank_one_based -= counts_[trial];
            }
        }
        return position;
    }

    int size() const { return size_; }

private:
    std::vector<int> counts_;
    int width_;
    int highest_bit_;
    int size_ = 0;
};

Witnesses fenwick(const History& history) {
    Witnesses first(history.payload.size(), -1);
    Fenwick visible(static_cast<int>(history.payload.size()));
    for (int time = 0; time < static_cast<int>(history.releases.size()); ++time) {
        for (const int i : history.releases[time]) {
            visible.insert(i);
        }
        for (const int i : history.releases[time]) {
            const int ordinal = visible.rank(i);
            mark(first, history, ordinal > 1 ? visible.select(ordinal - 1) : -1, i, time);
            if (ordinal < visible.size()) {
                mark(first, history, i, visible.select(ordinal + 1), time);
            }
        }
    }
    return first;
}

Witnesses reference(const History& history) {
    Witnesses initial_release(history.payload.size(), -1);
    for (int time = 0; time < static_cast<int>(history.releases.size()); ++time) {
        for (const int i : history.releases[time]) {
            require(initial_release[i] == -1, "row was inserted twice");
            initial_release[i] = time;
        }
    }
    const auto available = [&](int prefix, int time) {
        while (prefix >= 0) {
            if (initial_release[prefix] >= 0 && initial_release[prefix] <= time) {
                return history.payload[prefix];
            }
            --prefix;
        }
        return -1;
    };
    Witnesses first(history.payload.size(), -1);
    for (int i = 0; i < static_cast<int>(first.size()); ++i) {
        for (int time = 0; time < static_cast<int>(history.releases.size()); ++time) {
            if (available(i, time) != available(i - 1, time)) {
                first[i] = time;
                break;
            }
        }
    }
    return first;
}

int fixture() {
    require(reference({{0, 1, 0}, {{0, 2}, {1}}}) == Witnesses({0, 1, 1}),
            "late predecessor case differs");
    require(reference({{0, 0, 1}, {{0, 1, 2}}}) == Witnesses({0, -1, 0}),
            "atomic repeat case differs");
    int checked = 0;
    for (int size = 0, histories = 1; size <= 4; ++size, histories *= 6) {
        for (int code = 0; code < histories; ++code) {
            History example{std::vector<int>(size), std::vector<std::vector<int>>(3)};
            int x = code;
            for (int i = 0; i < size; ++i) {
                example.payload[i] = x % 2;
                example.releases[(x / 2) % 3].push_back(i);
                x /= 6;
            }
            const auto wanted = reference(example);
            require(scan(example) == wanted && ordered(example) == wanted && fenwick(example) == wanted,
                    "exhaustive first witness failed");
            ++checked;
        }
    }
    require(checked == 1555, "incomplete generated roster");
    return checked;
}

std::uint64_t next(std::uint64_t& seed) {
    seed ^= seed >> 12;
    seed ^= seed << 25;
    seed ^= seed >> 27;
    return seed * UINT64_C(2685821657736338717);
}

History generate(int n, int releases, std::uint64_t seed) {
    History data{std::vector<int>(n), std::vector<std::vector<int>>(releases)};
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int i = n - 1; i > 0; --i) {
        std::swap(order[i], order[next(seed) % (i + 1)]);
    }
    for (int i = 0; i < n; ++i) {
        const auto number = next(seed);
        const int value = static_cast<int>((number >> 8) % 16);
        data.payload[i] = i > 0 && (number & 7) != 0 ? data.payload[i - 1] : value;
        const int release = static_cast<int>((static_cast<std::int64_t>(i) * releases) / n);
        data.releases[release].push_back(order[i]);
    }
    require(std::all_of(data.releases.begin(), data.releases.end(),
                        [](const auto& batch) { return !batch.empty(); }),
            "empty generated release");
    return data;
}

void timing() {
    constexpr std::array<Route, 3> routes{scan, ordered, fenwick};
    constexpr std::array<const char*, 3> labels{"scan", "ordered", "fenwick"};
    constexpr std::array<std::pair<int, int>, 6> workload{
        {{4096, 32}, {4096, 128}, {65536, 32}, {65536, 1024}, {65536, 4096}, {262144, 512}}};
    constexpr std::uint64_t seed = 1337219619;
    std::cout << "rows,releases,repeat,position,route,elapsed_ns,eventually_required\n";
    for (const auto& shape : workload) {
        const auto data = generate(shape.first, shape.second, seed + 123 * shape.first + shape.second);
        const auto wanted = scan(data);
        const auto count = std::count_if(wanted.begin(), wanted.end(), [](int value) { return value >= 0; });
        for (Route route : routes) {
            require(route(data) == wanted, "warmup first witness differs");
        }
        for (int repeat = 0; repeat < 9; ++repeat) {
            for (int pos = 0; pos < static_cast<int>(routes.size()); ++pos) {
                const int kind = (repeat + pos) % routes.size();
                const auto start = std::chrono::steady_clock::now();
                const auto actual = routes[kind](data);
                const auto stop = std::chrono::steady_clock::now();
                require(actual == wanted, "measured first witness differs");
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
                std::cout << shape.first << ',' << shape.second << ',' << repeat << ',' << pos << ','
                          << labels[kind] << ',' << ns << ',' << count << '\n';
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto checked = fixture();
        if (argc == 2 && std::string(argv[1]) == "--fixture") {
            std::cout << "Exact small-horizon histories verified: " << checked << '\n';
        } else {
            require(argc == 1, "usage: index_bench [--fixture]");
            timing();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
