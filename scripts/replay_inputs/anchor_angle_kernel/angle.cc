#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
constexpr double clearance = 1e-11;
constexpr double guard = 1e-9;

bool reference(double c, double r, double s) {
    return std::asin(std::clamp(c, 0.0, 1.0)) -
           std::asin(std::min(r, 1.0)) - std::asin(std::min(s, 1.0)) > clearance;
}

bool decide(const double* row, bool algebra, int& fallbacks) {
    const double nx = row[1];
    const double na = row[2];
    if (!(nx > row[3] && na > row[4])) return false;
    const double c = std::abs(row[0]) / (nx * na);
    const double r = row[3] / nx;
    const double s = row[4] / na;
    if (!algebra) return reference(c, r, s);
    if (r > 1.0 - guard || s > 1.0 - guard || c > 1.0 - guard) {
        ++fallbacks;
        return reference(c, r, s);
    }
    const double p = std::sqrt(1.0 - r*r);
    const double q = std::sqrt(1.0 - s*s);
    const double sine = r*q + s*p;
    const double cosine = p*q - r*s;
    const double added = sine*std::cos(clearance) + cosine*std::sin(clearance);
    const double reach_limit = std::sin(clearance);
    if (std::abs(cosine - reach_limit) <= guard || std::abs(c - added) <= guard) {
        ++fallbacks;
        return reference(c, r, s);
    }
    return cosine > reach_limit && c > added;
}
}

extern "C" int angle_pair(const double* factors, std::size_t pairs, int algebra, unsigned char* verdicts) {
    int fallbacks = 0;
    for (std::size_t group = 0; group < pairs; ++group) {
        const std::size_t offset = group * 2;
        const bool first = decide(factors + offset * 5, algebra, fallbacks);
        const bool second = decide(factors + (offset + 1) * 5, algebra, fallbacks);
        verdicts[group] = static_cast<unsigned char>(first) + 2*static_cast<unsigned char>(second);
    }
    return fallbacks;
}
