#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
using Reward = std::int64_t;
constexpr Reward unreachable = -1;

struct Transition {
    Reward reward;
    int predecessor;
};

Transition better(Transition a, Transition b) {
    if (a.reward != b.reward) return a.reward > b.reward ? a : b;
    return a.predecessor < b.predecessor ? a : b;
}

void quadratic_transition(const int *labels, const int *weights, int n, int classes,
                          const std::vector<Reward> &previous, std::vector<Reward> &current,
                          int *parent) {
    std::vector<Reward> between(classes);
    for (int j = 1; j < n; ++j) {
        std::fill(between.begin(), between.end(), 0);
        for (int i = j - 1; i >= 0; --i) {
            const int value = labels[i];
            between[value] += weights[i];
            if (previous[i] == unreachable) continue;
            const Reward score = previous[i] + between[value];
            if (score >= current[j]) {
                // Moving backward encounters the earlier predecessor last.
                current[j] = score;
                parent[j] = i;
            }
        }
    }
}

void streaming_transition(const int *labels, const int *weights, int n, int classes,
                          const std::vector<Reward> &previous, std::vector<Reward> &current,
                          int *parent) {
    std::vector<Reward> prefix(classes), base(classes);
    std::vector<int> predecessor(classes, -1);
    int leaves = 1;
    while (leaves < classes) leaves *= 2;
    std::vector<Transition> maxima(2 * leaves, {unreachable, -1});
    for (int j = 1; j < n; ++j) {
        const int i = j - 1;
        const int value = labels[i];
        if (previous[i] != unreachable) {
            // The transformed transition offset may be negative.
            const Reward candidate = previous[i] - prefix[value];
            if (predecessor[value] < 0 || candidate > base[value]) {
                base[value] = candidate;
                predecessor[value] = i;
            }
        }

        prefix[value] += weights[i];
        if (predecessor[value] >= 0) {
            int node = leaves + value;
            maxima[node] = {base[value] + prefix[value], predecessor[value]};
            for (node /= 2; node > 0; node /= 2) {
                maxima[node] = better(maxima[2 * node], maxima[2 * node + 1]);
            }
        }
        current[j] = maxima[1].reward;
        parent[j] = maxima[1].predecessor;
    }
}
} // namespace

extern "C" int kam_frontier(int method, const int *labels, const int *weights, int n, int cap,
                            std::int64_t *result, int *retained) {
    if (method < 0 || method > 1 || n <= 0 || cap < 0 || cap > n) return -1;
    int classes = 0;
    for (int i = 0; i < n; ++i) {
        if (labels[i] < 0 || labels[i] >= n || weights[i] < 0) return -1;
        classes = std::max(classes, labels[i] + 1);
    }

    std::vector<Reward> suffix(n), by_class(classes);
    for (int i = n - 1; i >= 0; --i) {
        by_class[labels[i]] += weights[i];
        suffix[i] = by_class[labels[i]];
    }
    std::vector<Reward> previous(n, 0), current(n, unreachable);
    std::vector<int> parents(static_cast<std::size_t>(cap) * n, -1);
    Reward best = 0;
    int best_count = 0;
    int best_end = -1;
    for (int count = 1; count <= cap; ++count) {
        if (count > 1) {
            std::fill(current.begin(), current.end(), unreachable);
            auto advance = method == 0 ? quadratic_transition : streaming_transition;
            advance(labels, weights, n, classes, previous, current, parents.data() + (count - 1) * n);
            previous.swap(current);
        }
        for (int end = 0; end < n; ++end) {
            if (previous[end] == unreachable) continue;
            const Reward score = previous[end] + suffix[end];
            if (score > best) {
                best = score;
                best_count = count;
                best_end = end;
            }
        }
    }

    for (int count = best_count; count > 0; --count) {
        retained[count - 1] = best_end;
        best_end = parents[(count - 1) * n + best_end];
    }
    *result = best;
    return best_count;
}
