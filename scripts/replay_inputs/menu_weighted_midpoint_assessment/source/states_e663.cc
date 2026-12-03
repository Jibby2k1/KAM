// Exact nearest-bracket words and binary selectors used only in the menu stencil.
#include "cubature_e662.cc"

namespace {
void set_digit(U* choices,int j) {
    const int bit=j-1;
    choices[bit/64]|=U(1)<<(bit%64);
}
}

extern "C" int e663_brackets(const W* host,const W* donor,std::size_t n,W* lo,W* hi,U* digits) {
    if (n==0 || n>max_size) return -2;
    const int base=band_base(host,donor,n);
    if (base<0) return base;
    int max_depth=0;
    for (std::size_t c=0;c<n;++c) {
        I a=0,b=0;
        if (!decode(host[c],base,a) || !decode(donor[c],base,b)) return -2;
        const I s=a+b;
        I low=floor_grid(floor_half(s)), high=ceil_grid(s-floor_half(s));
        W left=nearest(4*low,base),right=nearest(4*high,base);
        std::fill(digits+4*c,digits+4*c+4,U(0));
        if (low!=high) {
            const U dl=U(s-2*low), du=U(2*high-s), den=dl+du;
            if (!dl || !du || (den&(den-1))) return -3;
            const int e=highbit(den);
            U rem=dl;
            while (rem) {
                const int k=__builtin_ctzll(rem);
                set_digit(digits+4*c,e-k);
                max_depth=std::max(max_depth,e-k);
                rem^=U(1)<<k;
            }
        } else if (host[c]==donor[c]) {
            left=host[c];
            right=host[c];
        }
        lo[c]=left;
        hi[c]=right;
    }
    return max_depth;
}

extern "C" int e663_audit_brackets(const W* h,const W* d,std::size_t n,const W* l,const W* u,const U* dig) {
    if (n==0 || n>max_size) return -2;
    const int base=band_base(h,d,n);
    if (base<0) return base;
    int found=0;
    for (std::size_t i=0;i<n;++i) {
        I a=0,b=0,lo=0,hi=0;
        if (!decode(h[i],base,a) || !decode(d[i],base,b) ||
            !decode(l[i],base,lo) || !decode(u[i],base,hi)) return -2;
        const U* row=dig+4*i;
        const I center=a+b;
        if (lo==hi) {
            if (2*lo!=center || l[i]!=u[i] || row[0] || row[1] || row[2] || row[3]) return -3;
            if (h[i]==d[i] ? l[i]!=h[i] : (!lo && l[i]!=0)) return -3;
            continue;
        }
        if (!lo && l[i]!=0) return -3;
        if (!hi && u[i]!=0) return -3;
        I neighbor=0;
        if (lo<std::min(a,b) || hi>std::max(a,b) || 2*lo>=center || 2*hi<=center ||
            !decode(next_word(l[i],true),base,neighbor) || neighbor!=hi) return -3;
        const U gap=U(2*(hi-lo));
        if (gap&(gap-1)) return -3;
        const int full=highbit(gap);
        // Independently reverse the selected bits back to the unreduced base-2 probability.
        U weight=0;
        for (int limb=0;limb<4;++limb) {
            U left=row[limb];
            while (left) {
                const int k=__builtin_ctzll(left);
                const int depth=limb*64+k+1;
                if (depth>full) return -3;
                weight+=U(1)<<(full-depth);
                found=std::max(found,depth);
                left^=U(1)<<k;
            }
        }
        if (weight!=U(center-2*lo)) return -3;
    }
    return found;
}
