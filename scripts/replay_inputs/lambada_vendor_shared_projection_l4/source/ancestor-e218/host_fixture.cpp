#include "fixture.hpp"

#include <iomanip>
#include <iostream>
#include <utility>

int main() {
    using namespace e218;

    require(bf16(1.F + std::ldexp(1.F,-8)) == 0x3f80U
                && bf16(1.F + std::ldexp(3.F,-8)) == 0x3f82U
                && bf16(-1.F - std::ldexp(1.F,-8)) == 0xbf80U
                && bf16(-0.F) == 0x8000U
                && as_float(0x3f82U) == 1.015625F,
            "BF16 exact signed zero or rounding-to-even changed");

    for (int i=0; i<compact_m; ++i) {
        const int b = i/40;
        const int j = i-40*b;
        require(live_at(Lane::compact,i) == i && live_at(Lane::prefix,i) == i
                    && live_at(Lane::shifted,i) == 64*b+24+j,
                "physical shifted crop differs from standalone reference");
    }
    require(different({0x0000},{0x8000}) == 1, "signed zero bit parity was weakened");
    for (int n : {1024,6144}) {
        for (auto seed : seeds) {
            auto f = fixture(seed,n);
            for (auto lane : lanes) {
                std::vector<Word> fake_d(index(rows(lane),n),0U);
                for (int row=0; row<4; ++row) {
                    for (int col=0; col<4; ++col) {
                        double expected = 0;
                        for (int j=0; j<k; ++j) {
                            expected += double(as_float(f.input[0][index(row,k,j)]))
                                      * double(as_float(f.weight[index(col,k,j)]));
                        }
                        Word b = bf16(static_cast<float>(expected));
                        require(b == exact_expected(row,col),"independent physical input dot differs from sentinel");
                        fake_d[index(live_at(lane,row),n,col)] = b;
                    }
                }
                for (const auto& ref : f.floating_reference) {
                    fake_d[index(live_at(lane,ref.row),n,ref.col)] = bf16(static_cast<float>(ref.exact_value));
                }
                auto selected = gather(fake_d,lane,n);
                const auto ok = integrity(f,lane,fake_d,selected);
                require(ok.dead==0 && ok.exact_fail==0 && ok.reference_fail==0 && ok.nonfinite==0,
                        "fixture rejected valid reference outputs");
                auto corrupted = selected;
                corrupted[0] ^= 1U;
                auto signed_zero_changed = integrity(f,lane,fake_d,corrupted);
                require(signed_zero_changed.exact_fail==1,"one-bit sentinel corruption not caught");
                if (lane==Lane::shifted) {
                    fake_d[0]=0x3f80U;
                    auto fail = integrity(f,lane,fake_d,selected);
                    require(fail.dead==1,"formerly zero dead row mutation bypassed check");
                }
            }
            std::cout << n << ' ' << seed << ' ' << std::hex << std::setfill('0')
                      << std::setw(16) << digest_words(f.input[0]) << ' '
                      << std::setw(16) << digest_words(f.input[1]) << ' '
                      << std::setw(16) << digest_words(f.input[2]) << ' '
                      << std::setw(16) << digest_words(f.weight) << std::dec << '\n';
        }
    }
}
