#include "../metal_exact_partial_rank/native.cc"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace {
class RankPool {
public:
    RankPool(std::size_t width, std::size_t queries, std::size_t workers)
        : width_(width), queries_(queries), workers_(workers), scratch_(width * workers) {
        try {
            for (std::size_t id = 0; id < workers_; ++id) {
                threads_.emplace_back(&RankPool::perform, this, id);
            }
        } catch (...) {
            close();
            throw;
        }
    }

    ~RankPool() { close(); }

    void select(const float* scores, std::uint32_t* output) {
        std::unique_lock<std::mutex> lock(mutex_);
        scores_ = scores;
        output_ = output;
        completed_ = 0;
        ++generation_;
        start_.notify_all();
        done_.wait(lock, [this] { return completed_ == workers_; });
        scores_ = nullptr;
        output_ = nullptr;
    }

private:
    void perform(std::size_t id) {
        auto* scratch = scratch_.data() + width_ * id;
        const auto first = queries_ * id / workers_;
        const auto stop = queries_ * (id + 1) / workers_;
        std::uint64_t current = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            start_.wait(lock, [this, current] { return shutting_down_ || generation_ != current; });
            if (shutting_down_) return;
            current = generation_;
            const float* scores = scores_;
            std::uint32_t* output = output_;
            lock.unlock();
            for (std::size_t query = first; query < stop; ++query) {
                select_row(scores + query * width_, width_, scratch, output + query * take);
            }
            lock.lock();
            if (++completed_ == workers_) done_.notify_one();
        }
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            shutting_down_ = true;
        }
        start_.notify_all();
        for (auto& worker : threads_) worker.join();
    }

    const std::size_t width_;
    const std::size_t queries_;
    const std::size_t workers_;
    std::vector<std::uint32_t> scratch_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    bool shutting_down_ = false;
    std::uint64_t generation_ = 0;
    std::size_t completed_ = 0;
    const float* scores_ = nullptr;
    std::uint32_t* output_ = nullptr;
};
}

extern "C" void* make_rank_pool(std::size_t width, std::size_t queries, std::size_t workers) {
    if (width < take || workers == 0 || workers > queries) return nullptr;
    try { return new RankPool(width, queries, workers); }
    catch (...) { return nullptr; }
}

extern "C" void rank_with_pool(void* pointer, const float* scores, std::uint32_t* output) {
    static_cast<RankPool*>(pointer)->select(scores, output);
}

extern "C" void free_rank_pool(void* pointer) {
    delete static_cast<RankPool*>(pointer);
}
