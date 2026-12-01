#include <metal_stdlib>
using namespace metal;

namespace {
constant float norm_guard = 1.0e-4f;
constant float comparison_guard = 2.0e-3f;
constant float tolerance = 1.0e-11f;

uchar screen(float dp, float ssx, float ssa, float rx, float ra) {
    if (!(isfinite(dp) && isfinite(ssx) && isfinite(ssa) && isfinite(rx) && isfinite(ra))) return 2;
    if (!(ssx >= 1.0e-20f && ssx <= 1.0e20f && ssa >= 1.0e-20f && ssa <= 1.0e20f && rx >= 0.f && ra >= 0.f)) return 2;
    const float nx = sqrt(ssx);
    const float na = sqrt(ssa);
    const float mx = max(nx, rx) * norm_guard;
    const float ma = max(na, ra) * norm_guard;
    if (nx < rx - mx || na < ra - ma) return 0;
    if (nx <= rx + mx || na <= ra + ma) return 2;
    const float r = rx / nx;
    const float s = ra / na;
    const float c = abs(dp) / (nx * na);
    if (r >= .975f || s >= .975f || c >= .995f) return 2;
    const float p = sqrt(1.f - r*r);
    const float q = sqrt(1.f - s*s);
    const float sine = r*q + s*p;
    const float cosine = p*q - r*s;
    // FP32 cos(1e-11) rounds to 1 and sin(1e-11) rounds to its argument.
    const float spaced = sine + cosine * tolerance;
    if (abs(cosine - tolerance) <= comparison_guard || abs(c - spaced) <= comparison_guard) return 2;
    return uchar(cosine > tolerance && c > spaced);
}

template <uint width, bool per_row>
void factor_one(device const float* query, device const float* query_anchor,
                device const float* key_diff, device const float* key_anchor,
                device const float* radii, device uchar* verdict,
                uint gid, uint lane, uint lanes) {
    const uint factor = gid / lanes;
    const uint row = factor >> 1u;
    const bool key = bool(factor & 1u);
    const uint offset = row * width;
    device const float* x = (key ? key_diff : query) + offset;
    device const float* a = (key ? key_anchor : query_anchor) + offset;
    float dp = 0.f;
    float ssx = 0.f;
    float ssa = 0.f;
    for (uint d = lane; d < width; d += lanes) {
        const float xd = x[d];
        const float ad = a[d];
        dp += xd * ad;
        ssx += xd * xd;
        ssa += ad * ad;
    }
    dp = simd_sum(dp);
    ssx = simd_sum(ssx);
    ssa = simd_sum(ssa);
    if (lane == 0u) {
        const uint r = (per_row ? row * 4u : 0u) + (key ? 2u : 0u);
        verdict[factor] = screen(dp, ssx, ssa, radii[r], radii[r + 1u]);
    }
}
}

#define ANGLE_ARGUMENTS device const float* q [[buffer(0)]], device const float* a [[buffer(1)]], \
    device const float* d [[buffer(2)]], device const float* b [[buffer(3)]], \
    device const float* r [[buffer(4)]], device uchar* out [[buffer(5)]], \
    uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
    uint lanes [[threads_per_simdgroup]]

kernel void scalar16(ANGLE_ARGUMENTS) { factor_one<16, false>(q, a, d, b, r, out, gid, lane, lanes); }
kernel void scalar64(ANGLE_ARGUMENTS) { factor_one<64, false>(q, a, d, b, r, out, gid, lane, lanes); }
kernel void rows16(ANGLE_ARGUMENTS) { factor_one<16, true>(q, a, d, b, r, out, gid, lane, lanes); }
kernel void rows64(ANGLE_ARGUMENTS) { factor_one<64, true>(q, a, d, b, r, out, gid, lane, lanes); }
