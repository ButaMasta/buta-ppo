// buta-ppo/src/action/default_action.hpp
#pragma once

#include "buta_ppo/ffi.h"

#include <array>
#include <cstddef>

namespace buta_ppo::action {

/**
 * @brief The policy's discrete actions: a table of 90 car controls (ground actions first, then air), and a mask of
 * the ones that make sense for a car's state. Based on GigaLearn's action set.
 *
 * Models are trained against this exact table. A change to its size stops old models from loading, and other
 * changes go unnoticed, so retrain after editing it (see docs/deploying.md).
 */
class DefaultAction {
private:
    static constexpr size_t ACTION_SPACE_SIZE = 90;

    std::array<ffi::CarControls, ACTION_SPACE_SIZE> actions_table_;
    std::array<bool, ACTION_SPACE_SIZE> ground_mask_;
    std::array<bool, ACTION_SPACE_SIZE> air_mask_;
    std::array<bool, ACTION_SPACE_SIZE> jump_mask_;
    std::array<bool, ACTION_SPACE_SIZE> boost_mask_;

public:
    DefaultAction();

    // The car controls of action `action_index`.
    [[nodiscard]] ffi::CarControls get_action(size_t action_index) const;

    // Writes 1 for each action the car can take in its current state and 0 for the rest. `out_mask` holds
    // ACTION_SPACE_SIZE floats.
    void get_action_mask(const ffi::CarState& car_state, float* out_mask) const;

    [[nodiscard]] constexpr size_t get_action_space_size() const { return ACTION_SPACE_SIZE; }
};

} // namespace buta_ppo::action
