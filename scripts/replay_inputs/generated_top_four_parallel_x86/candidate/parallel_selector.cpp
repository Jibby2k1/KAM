#include <cfenv>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

extern "C" int select_four_of_sixty_four(const float*, std::int64_t*, std::int64_t);

namespace {
constexpr std::int64_t min_parallel_rows = 256;

struct Work {
    const float* scores;
    std::int64_t* indices;
    std::int64_t rows;
    std::fenv_t floating_environment;
};

class Selector {
public:
    explicit Selector(int cpu) : helper_([this, cpu] { loop(cpu); }) {
        std::unique_lock<std::mutex> lock(state_mutex_);
        changed_.wait(lock, [this] { return ready_; });
    }

    ~Selector() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        helper_.join();
    }

    bool ready_to_use() const { return usable_; }
    int initial_helper_cpu() const { return initial_cpu_; }

    std::uint64_t completed_helper_calls() {
        std::lock_guard<std::mutex> lock(state_mutex_);
        return completed_helper_calls_;
    }

    int run(const float* scores, std::int64_t* indices, std::int64_t rows) {
        if (rows < min_parallel_rows) {
            return select_four_of_sixty_four(scores, indices, rows);
        }
        const std::int64_t split = rows / 2;
        Work upper{scores + split * 64, indices + split * 4, rows - split, {}};
        if (std::fegetenv(&upper.floating_environment) != 0) {
            return select_four_of_sixty_four(scores, indices, rows);
        }
        std::lock_guard<std::mutex> one_call(launch_mutex_);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            work_ = upper;
            pending_ = true;
            done_ = false;
        }
        changed_.notify_one();
        const int lower = select_four_of_sixty_four(scores, indices, split);
        std::unique_lock<std::mutex> lock(state_mutex_);
        changed_.wait(lock, [this] { return done_; });
        const int upper_result = result_;
        lock.unlock();
        if (upper_result < 0) {
            return select_four_of_sixty_four(scores, indices, rows);
        }
        // Retain the serial selector's reason at the first failing row.
        return lower != 0 ? lower : upper_result;
    }

private:
    void loop(int cpu) {
        bool usable = cpu < 0;
        int initial_cpu = -1;
#ifdef __linux__
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            cpu_set_t affinity;
            CPU_ZERO(&affinity);
            CPU_SET(cpu, &affinity);
            usable = pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity) == 0;
        }
        initial_cpu = sched_getcpu();
        if (cpu >= 0) {
            usable = usable && initial_cpu == cpu;
        }
#endif
        std::unique_lock<std::mutex> lock(state_mutex_);
        initial_cpu_ = initial_cpu;
        usable_ = usable;
        ready_ = true;
        changed_.notify_one();
        while (true) {
            changed_.wait(lock, [this] { return stopping_ || pending_; });
            if (stopping_) {
                break;
            }
            const Work task = work_;
            pending_ = false;
            lock.unlock();
            const int result = std::fesetenv(&task.floating_environment) == 0
                ? select_four_of_sixty_four(task.scores, task.indices, task.rows) : -1;
            lock.lock();
            result_ = result;
            if (result >= 0) {
                ++completed_helper_calls_;
            }
            done_ = true;
            changed_.notify_one();
        }
    }

    std::mutex launch_mutex_;
    std::mutex state_mutex_;
    std::condition_variable changed_;
    Work work_{};
    bool ready_ = false;
    bool usable_ = false;
    bool pending_ = false;
    bool done_ = false;
    bool stopping_ = false;
    int initial_cpu_ = -1;
    int result_ = 0;
    std::uint64_t completed_helper_calls_ = 0;
    std::thread helper_;
};
}

extern "C" void* make_parallel_selector(int helper_cpu) {
    try {
        auto* selector = new Selector(helper_cpu);
        if (selector->ready_to_use()) {
            return selector;
        }
        delete selector;
    } catch (...) {
        return nullptr;
    }
    return nullptr;
}

extern "C" int parallel_helper_initial_cpu(void* handle) {
    return static_cast<Selector*>(handle)->initial_helper_cpu();
}

extern "C" std::uint64_t parallel_helper_completed_calls(void* handle) {
    return static_cast<Selector*>(handle)->completed_helper_calls();
}

extern "C" int select_parallel_four(void* handle, const float* scores, std::int64_t* indices, std::int64_t rows) {
    return static_cast<Selector*>(handle)->run(scores, indices, rows);
}

extern "C" void close_parallel_selector(void* handle) {
    delete static_cast<Selector*>(handle);
}
