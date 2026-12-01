#include "angle.cc"
#include "prep.cc"
#include <limits>

extern "C" std::size_t repair_and_pack(const double* q, const double* a,
                                        const double* d, const double* b,
                                        const double* radii, std::size_t pairs,
                                        std::size_t width, int per_row,
                                        const unsigned char* factor_states,
                                        unsigned char* out) {
    std::size_t repaired = 0;
    int unused = 0;
    for (std::size_t i = 0; i < pairs; ++i) {
        unsigned char combined = 0;
        const std::size_t coordinate = i * width;
        for (std::size_t f = 0; f < 2; ++f) {
            unsigned char state = factor_states[i*2 + f];
            if (state > 2) return std::numeric_limits<std::size_t>::max();
            if (state == 2) {
                const double* x = (f == 0 ? q : d) + coordinate;
                const double* anchor = (f == 0 ? a : b) + coordinate;
                const double* radius = radii + (per_row ? i*4 : 0) + f*2;
                double stats[5];
                reduce(x, anchor, width, radius, stats);
                state = static_cast<unsigned char>(decide(stats, false, unused));
                ++repaired;
            }
            combined |= static_cast<unsigned char>(state << f);
        }
        out[i] = combined;
    }
    return repaired;
}
