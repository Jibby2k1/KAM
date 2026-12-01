#include "../metal_exact_partial_rank/native.cc"
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>

namespace {
struct Key64 {
    std::uint64_t score;
    std::uint32_t index;
};

std::uint64_t fp64_key(double score) {
    constexpr std::uint64_t sign = std::uint64_t{1} << 63;
    std::uint64_t bits;
    std::memcpy(&bits, &score, sizeof bits);
    if ((bits & ~sign) == 0) bits = 0;
    return bits ^ ((bits & sign) ? ~std::uint64_t{0} : sign);
}

void select_one(const double* scores, std::size_t width, std::uint64_t* scratch, std::uint32_t* result) {
    const auto probe = fp64_key(scores[0]);
    if (probe == fp64_key(scores[width / 2]) && probe == fp64_key(scores[width - 1]) &&
        std::all_of(scores, scores + width, [probe](double score) { return fp64_key(score) == probe; })) {
        for (std::size_t i = 0; i < take; ++i) result[i] = static_cast<std::uint32_t>(i);
        return;
    }
    for (std::size_t i = 0; i < width; ++i) scratch[i] = fp64_key(scores[i]);
    auto* kth = scratch + width - take;
    std::nth_element(scratch, kth, scratch + width);
    const auto cutoff = *kth;
    std::array<Key64, take> output;
    std::array<std::uint32_t, take> tied;
    std::size_t used = 0;
    std::size_t equal = 0;
    for (std::uint32_t i = 0; i < width; ++i) {
        const auto score = fp64_key(scores[i]);
        if (score > cutoff) output[used++] = Key64{score, i};
        if (score == cutoff && equal < take) tied[equal++] = i;
    }
    for (std::size_t i = 0; used < take; ++i) output[used++] = Key64{cutoff, tied[i]};
    std::sort(output.begin(), output.end(), [](Key64 a, Key64 b) {
        return a.score > b.score || (a.score == b.score && a.index < b.index);
    });
    for (std::size_t i = 0; i < take; ++i) result[i] = output[i].index;
}

void select_one(const float* scores, std::size_t width, std::uint32_t* scratch, std::uint32_t* result) {
    select_row(scores, width, scratch, result);
}

template <typename Score>
class SelectPool {
    using Word = std::conditional_t<std::is_same_v<Score, double>, std::uint64_t, std::uint32_t>;

public:
    SelectPool(std::size_t width, std::size_t batch, std::size_t workers)
        : width_(width), batch_(batch), workers_(workers), scratch_(width * workers) {
        try {
            for (std::size_t i = 0; i < workers_; ++i) threads_.emplace_back(&SelectPool::work, this, i);
        } catch (...) {
            close();
            throw;
        }
    }

    ~SelectPool() { close(); }

    void select(const Score* values, std::uint32_t* result) {
        std::unique_lock<std::mutex> lock(mutex_);
        values_ = values;
        result_ = result;
        completed_ = 0;
        ++generation_;
        start_.notify_all();
        done_.wait(lock, [this] { return completed_ == workers_; });
        values_ = nullptr;
        result_ = nullptr;
    }

private:
    void work(std::size_t id) {
        auto* local = scratch_.data() + width_ * id;
        const auto first = batch_ * id / workers_;
        const auto stop = batch_ * (id + 1) / workers_;
        std::uint64_t current = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            start_.wait(lock, [this, current] { return closing_ || generation_ != current; });
            if (closing_) return;
            current = generation_;
            const auto* values = values_;
            auto* result = result_;
            lock.unlock();
            for (std::size_t i = first; i < stop; ++i) select_one(values + i * width_, width_, local, result + i * take);
            lock.lock();
            if (++completed_ == workers_) done_.notify_one();
        }
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closing_ = true;
        }
        start_.notify_all();
        for (auto& worker : threads_) worker.join();
    }

    const std::size_t width_;
    const std::size_t batch_;
    const std::size_t workers_;
    std::vector<Word> scratch_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    bool closing_ = false;
    std::uint64_t generation_ = 0;
    std::size_t completed_ = 0;
    const Score* values_ = nullptr;
    std::uint32_t* result_ = nullptr;
};
}

extern "C" void native_top128_fp64(const double* rows, std::size_t width, std::size_t batch,
                                  std::uint64_t* scratch, std::uint32_t* out) {
    for (std::size_t i = 0; i < batch; ++i) select_one(rows + width * i, width, scratch, out + take * i);
}

extern "C" void* new_selector_pool(std::size_t width, std::size_t batch, std::size_t workers, int double_precision) {
    if (width < take || workers < 2 || workers > batch || workers > 4) return nullptr;
    try {
        if (double_precision) return new SelectPool<double>(width, batch, workers);
        return new SelectPool<float>(width, batch, workers);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void select_with_pool(void* pool, const void* values, std::uint32_t* result, int double_precision) {
    if (double_precision) static_cast<SelectPool<double>*>(pool)->select(static_cast<const double*>(values), result);
    else static_cast<SelectPool<float>*>(pool)->select(static_cast<const float*>(values), result);
}

extern "C" void free_selector_pool(void* pool, int double_precision) {
    if (double_precision) delete static_cast<SelectPool<double>*>(pool);
    else delete static_cast<SelectPool<float>*>(pool);
}
