// buta-ppo/src/state/state_setter.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "util/clone_ptr.hpp"

#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace buta_ppo::env { struct AgentMeta; }

namespace buta_ppo::state {

/**
 * @brief Sets up the arena at the start of each episode: where the cars and ball are, their speeds, boost.
 *
 * The env picks one setter per episode by weight and settles the cars' contacts afterwards, so a setter only has to
 * place things. Each env has its own copy, shared by all of its episodes.
 */
class StateSetter {
public:
    virtual ~StateSetter() = default;

    /**
     * @brief Places the cars and ball for a new episode.
     *
     * @param current_state Scratch to read the arena into and edit. Must match the arena on return.
     * @param agents Every car in the match, indexed into `current_state.cars` by `car_id`.
     * @param rng The env's RNG. Draw all randomness from it so a reseeded env replays the same episodes.
     */
    virtual void apply(
        const ffi::ArenaPtr& arena,
        ffi::ArenaState& current_state,
        const std::vector<env::AgentMeta>& agents,
        std::mt19937& rng
    ) = 0;

    [[nodiscard]] virtual std::unique_ptr<StateSetter> clone() const = 0;
};

/**
 * @brief A setter and how often the env picks it. Weights are relative, so {kickoff, 1} and {random, 3} start a
 * quarter of the episodes from kickoffs.
 */
struct StateSetterDistribution {
    util::ClonePtr<StateSetter> setter;
    float weight = 1.0f;

    StateSetterDistribution(std::unique_ptr<StateSetter> s, float w)
        : setter(std::move(s)), weight(w) {}
};

} // namespace buta_ppo::state
