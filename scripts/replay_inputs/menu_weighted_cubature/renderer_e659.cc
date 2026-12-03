// Exact common-grid renderer and independent output audit. No model or tensor runtime.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using W = std::uint16_t;
using I = std::int64_t;
using U = std::uint64_t;
using Wide = __int128_t;
using UWide = __uint128_t;
constexpr std::size_t max_size = 7 * 4096;
constexpr int max_spread = 40;

int shift(W w) { return std::max(0, int((w >> 7) & 255)-1); }
int mant(W w) { return (w & 127) + ((w & 0x7f80) ? 128 : 0); }
bool finite(W w) { return (w & 0x7f80) != 0x7f80; }
U absval(I v) { return v < 0 ? U(-v) : U(v); }
int highbit(U v) { return 63 - __builtin_clzll(v); }  // Nonzero arguments only.

bool decode(W word, int base, I& out) {
    if (!finite(word)) return false;
    I mag = mant(word);
    if (mag) {
        const int delta = shift(word)-base;
        if (delta < 0) {
            const int bits = -delta;
            if (bits > 7 || (mag & ((I(1)<<bits)-1))) return false;
            mag >>= bits;
        } else {
            if (delta > 49) return false;
            mag <<= delta;
        }
    }
    out = (word & 0x8000) ? -mag : mag;
    return true;
}

W make_word(int m, int s, bool negative) {
    const unsigned lane = s == 0 && m < 128 ? unsigned(m) : unsigned((s+1)*128 + m-128);
    return W((negative ? 0x8000u : 0u) | lane);
}

W nearest(I numerator, int base) {
    const U mag = absval(numerator);
    if (!mag) return 0;
    const int exponent = std::max(0,highbit(mag)+base-9);
    const int denominator = exponent+2-base;
    U m = denominator <= 0 ? mag << unsigned(-denominator) : mag >> unsigned(denominator);
    if (denominator > 0) {
        const U half = U(1) << unsigned(denominator-1);
        const U rem = mag & (half*2-1);
        if (rem > half || (rem == half && (m & 1))) ++m;
    }
    if (m == 256) return make_word(128,exponent+1,numerator<0);
    return make_word(int(m),exponent,numerator<0);
}

I floor_pos(I x) {
    if (x < 256) return x;
    const int e = highbit(U(x))-7;
    return (x >> e) << e;
}
I ceil_pos(I x) {
    const I lo = floor_pos(x);
    return lo == x ? x : lo+(I(1)<<(highbit(U(x))-7));
}
I floor_grid(I x) { return x >= 0 ? floor_pos(x) : -ceil_pos(-x); }
I ceil_grid(I x)  { return x >= 0 ? ceil_pos(x)  : -floor_pos(-x); }
I floor_half(I x) { return x/2 - (x < 0 && (x%2)); }

struct Band { I lo, hi, step; };

Band interval_at(I x) {
    const U m = absval(x);
    if (m < 256) return {-255,255,1};
    const I step = I(1) << (highbit(m)-7);
    return x > 0 ? Band{128*step,255*step,step} : Band{-255*step,-128*step,step};
}

// E655's descending two-pointer interval sweep in a common integer grid.
bool closest_pair(I h,I d,I& lower,I& upper) {
    const I total = h+d, mid = floor_half(total);
    const I lo = std::min(h,d), hi = std::max(h,d);
    Band x=interval_at(floor_grid(mid)), y=interval_at(ceil_grid(total-mid));
    while (x.hi >= lo && y.lo <= hi) {
        const I l=std::max({lo,x.lo,total-y.hi});
        const I u=std::min({mid,x.hi,total-y.lo});
        const I small=std::min(x.step,y.step);
        if (l<=u && (total & (small-1))==0) {
            const I mask=std::max(x.step,y.step)-1;
            const I residue=y.step>x.step ? total & mask : 0;
            lower=u-((u-residue)&mask);
            if (lower>=l) {
                upper=total-lower;
                return true;
            }
        }
        const I reflected=total-y.hi;
        const I old_left=x.lo;
        if (old_left>=reflected) x=interval_at(floor_grid(old_left-1));
        if (reflected>=old_left) y=interval_at(ceil_grid(y.hi+1));
    }
    return false;
}

W exact_word(I x,I h,I d,W hw,W dw,int base) {
    if (x==h) return hw;
    if (x==d) return dw;
    return nearest(4*x,base);
}

int band_base(const W* h,const W* d,std::size_t n) {
    int low=254, high=0;
    for (std::size_t i=0;i<n;++i) {
        if (!finite(h[i]) || !finite(d[i])) return -2;
        for (const W word : {h[i],d[i]}) {
            if (!mant(word)) continue;
            low=std::min(low,shift(word)); high=std::max(high,shift(word));
        }
    }
    if (high-low > max_spread) return -1;
    return std::max(0,low-2);
}

W next_word(W w,bool upward) {
    if ((w & 0x7fff)==0) return upward ? 0x0001 : 0x8001;
    if (w & 0x8000) return upward ? W(w-1) : W(w+1);
    return upward ? W(w+1) : W(w-1);
}

bool rounding_cell(W out,W h,W d,I numerator,int base,I& v) {
    if (!decode(out,base,v)) return false;
    if (h == d) return out == h;
    if (!v && out != (numerator<0 ? 0x8000u : 0u)) return false;
    if (4*v == numerator) return true;
    I adj=0;
    if (!decode(next_word(out,numerator>4*v),base,adj)) return false;
    const U e=absval(4*v-numerator), other=absval(4*adj-numerator);
    return e < other || (e == other && !(out&1));
}

bool complement_word(W w,I v,I h,I d,W hw,W dw) {
    if (v==h) return w==hw;
    if (v==d) return w==dw;
    return v!=0 || w==0;  // A nonzero exact value already determines its finite word.
}

// Independent certificate: enumerate ONLY the strictly better lower-half
// bins. Within each reflected band, prove the feasible residue interval empty.
bool no_closer(I lower,I total) {
    const I mid=floor_half(total);
    if (lower>=mid) return true;
    for (I point=ceil_grid(lower+1); point<=mid; ) {
        const Band x=interval_at(point);
        const I last=std::min(x.hi,mid);
        for (I high=ceil_grid(total-last); high<=total-point; ) {
            const Band y=interval_at(high);
            // Test powers of two with signed remainder, distinct from the render mask.
            const I spacing=std::max(x.step,y.step);
            const I small=std::min(x.step,y.step);
            if (total%small==0) {
                const I residue=y.step>x.step ? total%y.step : 0;
                const I upper=std::min(last,total-y.lo);
                const I lower_bound=std::max(point,total-y.hi);
                I rem=(upper-residue)%spacing;
                if (rem<0) rem+=spacing;
                if (upper-rem>=lower_bound) return false;
            }
            high=ceil_grid(y.hi+1);
        }
        point=ceil_grid(x.hi+1);
    }
    return true;
}

void export_wide(Wide v,U* dest) {
    const auto bits=static_cast<UWide>(v);
    dest[0]=U(bits);
    dest[1]=U(bits>>64);
}

}  // namespace

extern "C" int e659_render(const W* h,const W* d,const std::uint8_t* signs,std::size_t n,
                           int balanced,W* out) {
    if (n==0 || n>max_size || (balanced!=0 && balanced!=1)) return -2;
    const int base=band_base(h,d,n);
    if (base<0) return base;
    for (std::size_t i=0;i<n;++i) {
        I a=0,b=0;
        if (!decode(h[i],base,a) || !decode(d[i],base,b)) return -2;
        for (int k=1;k<4;++k) out[(k-1)*n+i]=h[i]==d[i] ? h[i] : nearest((4-k)*a+k*b,base);
        if (!balanced) continue;
        if (signs[i]>1) return -2;
        W lw=h[i],uw=d[i];
        if (a!=b) {
            I lower=0,upper=0;
            if (!closest_pair(a,b,lower,upper)) return -2;
            lw=exact_word(lower,a,b,h[i],d[i],base);
            uw=exact_word(upper,a,b,h[i],d[i],base);
        }
        out[3*n+i]=signs[i] ? uw : lw;
        out[4*n+i]=signs[i] ? lw : uw;
    }
    return base;
}

extern "C" int e659_audit(const W* h,const W* d,const std::uint8_t* signs,std::size_t n,
                          int balanced,const W* out,U* numbers,U* flags) {
    if (n==0 || n>max_size || (balanced!=0 && balanced!=1)) return -2;
    const int base=band_base(h,d,n);
    if (base<0) return base;
    // raw square, three triples of (dot,squared,error numerator over 16), jitter numerator over 4.
    std::array<Wide,11> sums{};
    std::array<U,4> counts{};  // Endpoint signed zeros, midpoint fallback, actual signed zero writes, bitwise collisions.
    for (std::size_t i=0;i<n;++i) {
        I a=0,b=0;
        if (!decode(h[i],base,a) || !decode(d[i],base,b)) return -2;
        const I u=b-a;
        sums[0]+=Wide(u)*u;
        counts[0]+=(a==b && h[i]!=d[i]);
        for (int k=1;k<4;++k) {
            const W word=out[(k-1)*n+i];
            I v=0;
            if (!rounding_cell(word,h[i],d[i],(4-k)*a+k*b,base,v)) return -3;
            const I edit=v-a, err=4*edit-k*u;
            const int offset=1+3*(k-1);
            sums[offset]+=Wide(edit)*u;
            sums[offset+1]+=Wide(edit)*edit;
            sums[offset+2]+=Wide(err)*err;
            counts[2]+=(word==0x8000);
        }
        if (!balanced) continue;
        if (signs[i]>1) return -2;
        I x=0,y=0;
        const W lower=out[(signs[i] ? 4 : 3)*n+i], upper=out[(signs[i] ? 3 : 4)*n+i];
        if (!decode(lower,base,x) || !decode(upper,base,y)) return -3;
        if (a==b) {
            if (lower!=h[i] || upper!=d[i]) return -3;
        } else {
            if (x<std::min(a,b) || y>std::max(a,b) || x>y || x+y!=a+b) return -3;
            if (!complement_word(lower,x,a,b,h[i],d[i]) || !complement_word(upper,y,a,b,h[i],d[i])) return -3;
            if (!no_closer(x,a+b)) return -3;
            counts[1]+=(x==std::min(a,b) && y==std::max(a,b));
        }
        const I chord=y-x;
        sums[10]+=Wide(chord)*chord;
    }
    const std::array<const W*,5> ray{h,out,out+n,out+2*n,d};
    for (std::size_t i=0,bit=0;i<ray.size();++i)
        for (std::size_t j=i+1;j<ray.size();++j,++bit)
            if (std::memcmp(ray[i],ray[j],n*sizeof(W))==0) counts[3]|=U(1)<<bit;
    for (std::size_t s=0;s<sums.size();++s) export_wide(sums[s],numbers+2*s);
    for (std::size_t s=0;s<counts.size();++s) flags[s]=counts[s];
    return base;
}
