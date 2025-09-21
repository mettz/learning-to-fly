
#include "training.h"

#include <chrono>


template <typename T_ABLATION_SPEC>
void run(){
    using namespace learning_to_fly::config;

    using CONFIG = learning_to_fly::config::Config<T_ABLATION_SPEC>;
    using TI = typename CONFIG::TI;

#ifdef LEARNING_TO_FLY_IN_SECONDS_BENCHMARK
    constexpr TI NUM_RUNS = 1;
#else
    constexpr TI NUM_RUNS = 10;
#endif

    std::cout << "Starting training with config:\n";
    std::cout << "DISTURBANCE: " << (T_ABLATION_SPEC::DISTURBANCE ? "true" : "false") << "\n";
    std::cout << "OBSERVATION_NOISE: " << (T_ABLATION_SPEC::OBSERVATION_NOISE ? "true" : "false") << "\n";
    std::cout << "ASYMMETRIC_ACTOR_CRITIC: " << (T_ABLATION_SPEC::ASYMMETRIC_ACTOR_CRITIC ? "true" : "false") << "\n";
    std::cout << "ROTOR_DELAY: " << (T_ABLATION_SPEC::ROTOR_DELAY ? "true" : "false") << "\n";
    std::cout << "ACTION_HISTORY: " << (T_ABLATION_SPEC::ACTION_HISTORY ? "true" : "false") << "\n";
    std::cout << "ENABLE_CURRICULUM: " << (T_ABLATION_SPEC::ENABLE_CURRICULUM ? "true" : "false") << "\n";
    std::cout << "RECALCULATE_REWARDS: " << (T_ABLATION_SPEC::RECALCULATE_REWARDS ? "true" : "false") << "\n";
    std::cout << "USE_INITIAL_REWARD_FUNCTION: " << (T_ABLATION_SPEC::USE_INITIAL_REWARD_FUNCTION ? "true" : "false") << "\n";
    std::cout << "INIT_NORMAL: " << (T_ABLATION_SPEC::INIT_NORMAL ? "true" : "false") << "\n";
    std::cout << "EXPLORATION_NOISE_DECAY: " << (T_ABLATION_SPEC::EXPLORATION_NOISE_DECAY ? "true" : "false") << "\n";

    for (TI run_i = 0; run_i < NUM_RUNS; run_i++){
        std::cout << "Run " << run_i << "\n";
        auto start = std::chrono::high_resolution_clock::now();
        learning_to_fly::TrainingState<CONFIG> ts;
        learning_to_fly::init(ts, run_i);

        for(TI step_i=0; step_i < CONFIG::STEP_LIMIT; step_i++){
            learning_to_fly::step(ts);
        }

        learning_to_fly::destroy(ts);
        auto end = std::chrono::high_resolution_clock::now();

        std::cout << "Training took: " << std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count() << "s" << std::endl;
    }
}


int main(){
    run<learning_to_fly::config::DEFAULT_ABLATION_SPEC>();
    return 0;
}