// Common-grid exact threshold census. E659 defines immutable word operations.
#include "renderer_e659.cc"
#include <unordered_map>

extern "C" int e662_band(const W* h,const W* d,std::size_t n,U* rows,U* moments,std::size_t* count) {
    if (n==0 || n>max_size) return -2;
    const int base=band_base(h,d,n);
    if (base<0) return base;
    Wide raw=0, weighted_four=0, initial_four=0;
    std::unordered_map<U,Wide> switches;
    for (std::size_t i=0;i<n;++i) {
        I a=0,b=0;
        if (!decode(h[i],base,a) || !decode(d[i],base,b)) return -2;
        const I delta=b-a, total=a+b;
        raw+=Wide(delta)*delta;
        const I lower=floor_grid(floor_half(total));
        const I upper=ceil_grid(total-floor_half(total));
        if (lower==upper) {
            if (2*lower!=total) return -3;
            continue;
        }
        if (lower<std::min(a,b) || upper>std::max(a,b)) return -3;
        const I dl=total-2*lower, du=2*upper-total;
        if (dl<=0 || du<=0) return -3;
        const W lo_word=nearest(4*lower,base);
        const W hi_word=nearest(4*upper,base);
        // Exact neighbor cell audit uses global adjacent words, not local band traversal.
        I neighbor=0,lo_real=0,hi_real=0;
        if (!decode(lo_word,base,lo_real) || !decode(hi_word,base,hi_real) ||
            !decode(next_word(lo_word,true),base,neighbor) || lo_real!=lower ||
            hi_real!=upper || neighbor!=upper) return -3;
        const U den=U(dl+du);
        const U num=U(dl);
        if (den & (den-1)) return -3;
        const int reduction=__builtin_ctzll(num);
        const int bits=highbit(den)-reduction;
        const U odd=num>>reduction;
        if (bits<1 || bits>63 || odd >= (U(1)<<bits) || odd>=(U(1)<<58)) return -3;
        const U key=(odd<<6)|U(bits);
        switches[key]+=Wide(dl)*dl-Wide(du)*du;
        weighted_four+=Wide(dl)*du;
        initial_four+=Wide(du)*du;
    }
    std::size_t at=0;
    for (const auto& row : switches) {
        rows[3*at]=row.first;
        export_wide(row.second,rows+3*at+1);
        ++at;
    }
    *count=at;
    export_wide(raw,moments);
    export_wide(weighted_four,moments+2);
    export_wide(initial_four,moments+4);
    return base;
}
