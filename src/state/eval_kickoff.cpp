// buta-ppo/src/state/eval_kickoff.cpp
#include "setters.hpp"
#include "state_setter.hpp"
#include "util/math_utils.hpp"
#include "env/rocketsim_env.hpp"

#include <cstdint>
#include <memory>
#include <random>

namespace buta_ppo::state {

// Seeded from (bank_seed, index) instead of the env's RNG, so a start depends only on its bank entry. Evaluation
// plays argmax on both sides, so without the jitter every game from one kickoff spot would play out the same.
class EvalKickoffSetter : public StateSetter {
private:
    uint32_t bank_seed_;
    uint32_t index_;
    float pos_jitter_;
    float yaw_jitter_;

public:
    EvalKickoffSetter(uint32_t bank_seed, uint32_t index, float pos_jitter, float yaw_jitter)
        : bank_seed_(bank_seed), index_(index), pos_jitter_(pos_jitter), yaw_jitter_(yaw_jitter) {}

    void apply(
        const ffi::ArenaPtr& arena,
        ffi::ArenaState& current_state,
        const std::vector<env::AgentMeta>& agents,
        std::mt19937& /*rng*/
    ) override {
        std::seed_seq seq{bank_seed_, index_};
        std::mt19937 local_rng(seq);
        ffi::reset_to_random_kickoff(arena, local_rng(), true);
        ffi::get_arena_state(arena, current_state);

        std::uniform_real_distribution<float> pos_jitter_rand(-pos_jitter_, pos_jitter_);
        std::uniform_real_distribution<float> yaw_jitter_rand(-yaw_jitter_, yaw_jitter_);
        for (const env::AgentMeta& agent : agents) {
            auto& car = current_state.cars[agent.car_id];
            auto& phys = car.phys;

            phys.pos[0] += pos_jitter_rand(local_rng);
            phys.pos[1] += pos_jitter_rand(local_rng);

            float pitch, yaw, roll;
            util::math::mat3_to_euler(phys.rot_mat, pitch, yaw, roll);
            yaw += yaw_jitter_rand(local_rng);
            util::math::euler_to_mat3(pitch, yaw, roll, phys.rot_mat);

            ffi::set_car_state(arena, agent.car_id, car);
        }

        ffi::get_arena_state(arena, current_state);
    }

    [[nodiscard]] std::unique_ptr<StateSetter> clone() const override {
        return std::make_unique<EvalKickoffSetter>(*this);
    }
};

std::unique_ptr<StateSetter> create_eval_kickoff_setter(uint32_t bank_seed, uint32_t index, float pos_jitter,
                                                        float yaw_jitter) {
    return std::make_unique<EvalKickoffSetter>(bank_seed, index, pos_jitter, yaw_jitter);
}

} // namespace buta_ppo::state
