// buta-ppo/src/reward/reward_manager.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "util/clone_ptr.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace buta_ppo::env { struct AgentMeta; }

namespace buta_ppo::reward {

/**
 * @brief A reward computed for every agent each physics tick.
 *
 * Each env holds one instance shared by all of its agents, so per-agent state must be indexed by `agent.car_id`.
 */
class RewardFunction {
public:
    virtual ~RewardFunction() = default;

    /**
     * @brief Called at the start of every episode, before its first tick. Override to clear state kept between ticks.
     */
    virtual void reset(const ffi::ArenaState& /*initial_state*/) {}

    /**
     * @brief Called once per sim tick before `get_reward` is called for any agent.
     * Use this to compute state shared across agents for the current tick.
     *
     * @param agents All agents in the environment.
     * @param current_state The current tick state.
     * @param previous_state The previous tick state.
     */
    virtual void pre_tick(
        const std::vector<env::AgentMeta>& /*agents*/,
        const ffi::ArenaState& /*current_state*/,
        const ffi::ArenaState& /*previous_state*/
    ) {}

    /**
     * @brief Computes the reward value for a specific agent at the current sim tick.
     *
     * @param agent The agent receiving the reward.
     * @param current_state The current tick state.
     * @param previous_state The previous tick state.
     * @return The scalar, typically -1.0f to 1.0f, to multiply the weight of the reward by.
     */
    virtual float get_reward(
        const env::AgentMeta& agent,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) = 0;

    /**
     * @brief Whether this is a `TeamRewardFunction`. Don't override this, subclass `TeamRewardFunction` instead.
     */
    [[nodiscard]] virtual bool is_team_reward() const { return false; }

    [[nodiscard]] virtual std::unique_ptr<RewardFunction> clone() const = 0;
};

/**
 * @brief Abstract class for rewards that only depend on the team, such as goals or possession.
 *
 * `get_team_reward` is called once per team per sim tick, and every agent on that team receives the value.
 */
class TeamRewardFunction : public RewardFunction {
public:
    /**
     * @brief Computes the reward value for a team at the current sim tick.
     *
     * @param team The team receiving the reward.
     * @param current_state The current tick state.
     * @param previous_state The previous tick state.
     * @return The scalar, typically -1.0f to 1.0f, to multiply the weight of the reward by.
     */
    virtual float get_team_reward(
        ffi::Team team,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) = 0;

    float get_reward(
        const env::AgentMeta& agent,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) final;

    [[nodiscard]] bool is_team_reward() const final { return true; }
};

/**
 * @brief Optional transforms applied to a reward's per-step values after they are computed for every agent.
 */
struct RewardOptions {
    // Fraction of an agent's own reward it keeps, in [0, 1]. The rest is split evenly among its teammates.
    // Has no effect for agents without teammates.
    float self_share = 1.0f;
    // How much of the opponent team's reward is subtracted, >= 0. At 1 the two teams' rewards cancel out.
    float opp_scale = 0.0f;

    [[nodiscard]] bool is_default() const {
        return self_share == 1.0f && opp_scale == 0.0f;
    }
};

/**
 * @brief Telemetry accumulated for a reward over learner agent steps.
 */
struct RewardAccumulation {
    // Sum of the weighted values before the `RewardOptions` transforms.
    double raw = 0.0;
    // Sum of the absolute per-step values the agents received, after the transforms.
    double magnitude = 0.0;
};

struct RewardEntry {
    std::string name;
    util::ClonePtr<RewardFunction> function;
    float weight;
    RewardOptions options;
    RewardAccumulation accumulate;

    RewardEntry(std::string n, std::unique_ptr<RewardFunction> f, float w, RewardOptions o = {})
        : name(std::move(n)), function(std::move(f)), weight(w), options(o) {}
};

/**
 * @brief Checks reward entries for invalid options, and finds settings that likely don't do what was intended.
 * Throws `std::invalid_argument` on invalid entries.
 *
 * @param rewards The reward entries to check.
 * @param largest_team The most players on one team in any match layout used.
 * @param has_empty_team Whether any match layout used has a team with no players.
 * @return Warnings for entries that are valid but likely misconfigured.
 */
[[nodiscard]] std::vector<std::string> validate_reward_entries(
    const std::vector<RewardEntry>& rewards,
    size_t largest_team,
    bool has_empty_team
);

// This tick's unweighted value for each reward a metric reads, indexed by `car_id`.
struct RewardTickValues {
    static constexpr size_t MAX_CARS = std::extent_v<decltype(ffi::ArenaState::cars)>;
    // One row per recorded entry, in the order `RewardManager::track_tick_values` handed out their slots.
    std::vector<std::array<float, MAX_CARS>> values;
};

/**
 * @brief Computes, weights and transforms an env's rewards, and accumulates their telemetry.
 *
 * Each step is `begin_step`, then `accumulate_tick` once per sim tick, then `end_step`.
 */
class RewardManager {
private:
    std::vector<RewardEntry> rewards_;
    ffi::ArenaState previous_state_;
    std::unordered_map<std::string, RewardAccumulation> telemetry_breakdown_;

    // Agent layout, bound on reset. Teams are indexed by their `ffi::Team` value.
    size_t num_agents_ = 0;
    std::vector<size_t> agent_teams_;
    std::array<size_t, 2> team_sizes_{};

    // Per-step values indexed by `[entry * num_agents_ + agent]`. Kept as members to avoid allocating each step.
    std::vector<float> step_raw_;
    std::vector<float> step_received_;

    // Values recorded for metrics. `tracked_slot_[entry]` is the entry's row in `tick_values_`, or -1 when no metric
    // reads it. This is empty until a metric asks, so nothing is recorded otherwise.
    std::vector<int> tracked_slot_;
    RewardTickValues tick_values_;

    // Calls the reward once per team that has agents.
    void accumulate_team_reward(TeamRewardFunction& function, float weight, float* raw, int slot,
                                const std::vector<env::AgentMeta>& agents, const ffi::ArenaState& current_state);

    // Calls the reward once per agent.
    void accumulate_agent_reward(RewardFunction& function, float weight, float* raw, int slot,
                                 const std::vector<env::AgentMeta>& agents, const ffi::ArenaState& current_state);

    // Applies a reward's `RewardOptions` to its step values for every agent.
    void apply_options(const RewardEntry& entry, const float* raw, float* received) const;

public:
    // Deep-copies the entries and resets their telemetry.
    void set_rewards(const std::vector<RewardEntry>& rewards);

    // Starts recording a reward's value each tick for a metric. Returns its row in `tick_values()`, or -1 if no
    // reward has that name.
    int track_tick_values(const std::string& name);

    void clear_tick_values() {
        tracked_slot_.clear();
        tick_values_.values.clear();
    }

    [[nodiscard]] const RewardTickValues& tick_values() const { return tick_values_; }

    // Starts an episode: resets every reward and the previous state. Also records the agent layout.
    void reset(const std::vector<env::AgentMeta>& agents, const ffi::ArenaState& initial_state);

    // Clears the per-step values.
    void begin_step();

    // Calls `pre_tick` on every reward, adds every agent's weighted reward for this tick to the step's values, and
    // updates the previous state.
    void accumulate_tick(const std::vector<env::AgentMeta>& agents, const ffi::ArenaState& current_state);

    // Applies each reward's `RewardOptions` to the step's values, adds the results to the agents' rewards, and
    // accumulates telemetry, leaving out `untracked_team` (the PFSP opponents).
    void end_step(std::vector<float>& rewards, std::optional<ffi::Team> untracked_team = std::nullopt);

    // Publishes the totals accumulated since the last call and begins new ones.
    void update_telemetry();

    // Totals as of the last `update_telemetry()`.
    [[nodiscard]] const std::unordered_map<std::string, RewardAccumulation>& get_telemetry() const {
        return telemetry_breakdown_;
    }
};

} // namespace buta_ppo::reward
