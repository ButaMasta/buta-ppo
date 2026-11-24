// buta-ppo/src/state/setters.hpp
#pragma once

#include "state_setter.hpp"

#include <cstdint>
#include <memory>

namespace buta_ppo::state {

/**
 * @brief A random kickoff, as in a real match.
 */
std::unique_ptr<StateSetter> create_default_kickoff_setter();

/**
 * @brief What `create_random_state_setter` randomizes. The defaults are fully random.
 */
struct RandomStateOptions {
    // Give the ball a random velocity, otherwise it starts still.
    bool random_ball_speed = true;
    // Give the cars random velocities, otherwise they start still.
    bool random_car_speed = true;
    // Keep the cars upright on the floor, otherwise they're in the air at any rotation.
    bool cars_on_ground = false;
};

/**
 * @brief The ball and cars at random spots on the field, with random boost, e.g.
 * `create_random_state_setter({.cars_on_ground = true})`.
 */
std::unique_ptr<StateSetter> create_random_state_setter(RandomStateOptions options = {});

/**
 * @brief Kickoff `index` of the bank `bank_seed`, with each car moved up to `pos_jitter` uu and turned up to
 * `yaw_jitter` radians. The same arguments always give the same start. Used by evaluation.
 */
std::unique_ptr<StateSetter> create_eval_kickoff_setter(uint32_t bank_seed, uint32_t index, float pos_jitter,
                                                        float yaw_jitter);

} // namespace buta_ppo::state
