#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>

constexpr std::size_t Key = 64;
constexpr std::size_t Window = 2048;

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    std::ifstream queries(argv[1],std::ios::binary), train(argv[2],std::ios::binary);
    std::ofstream shared(argv[3],std::ios::binary);
    if (!queries || !train || !shared) return 1;

    // Full byte equality is checked on every hash-proposed overlap.
    std::unordered_set<std::string> held, overlaps;
    std::array<char,Key> query{};
    while (queries.read(query.data(),query.size())) held.emplace(query.data(),query.size());
    if (queries.gcount() || held.empty()) return 2;
    constexpr std::uint64_t base = 257;
    auto hash = [](const char* a) {
        std::uint64_t h=0;
        for (std::size_t i=0;i<Key;i++) h=h*base+static_cast<unsigned char>(a[i])+1;
        return h;
    };
    std::unordered_set<std::uint64_t> candidates;
    for (const auto& key : held) candidates.insert(hash(key.data()));
    std::uint64_t decay=1;
    for (std::size_t i=1;i<Key;i++) decay*=base;
    std::uint64_t checked=0;
    std::array<char,Window> block{};
    while (train.read(block.data(),block.size())) {
        auto value=hash(block.data());
        for (std::size_t i=0;i<=Window-Key;i++) {
            if (i%2==0 && candidates.count(value)) {
                std::string key(block.data()+i,Key);
                if (held.count(key)) overlaps.emplace(key);
            }
            if (i%2==0) checked++;
            if (i<Window-Key) {
                const std::uint64_t old=static_cast<unsigned char>(block[i])+1;
                const std::uint64_t next=static_cast<unsigned char>(block[i+Key])+1;
                value=(value-old*decay)*base+next;
            }
        }
    }
    if (train.gcount() || !checked) return 2;
    for (const auto& key : overlaps) shared.write(key.data(),Key);
    if (!shared) return 3;
    std::cout << checked << " " << held.size() << " " << overlaps.size() << "\n";
}
