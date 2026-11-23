// buta-ppo/src/metric/metric_manager.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "util/clone_ptr.hpp"

#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <cstdint>

namespace buta_ppo::env { struct AgentMeta; }
namespace buta_ppo::reward { struct RewardTickValues; class RewardManager; }

namespace buta_ppo::metric {

/**
 * @brief A value measured for every learner agent each physics tick and logged as its average, `Metrics/<name>`.
 *
 * `get_metric` is `const`, so a metric keeps no state between ticks. Compare against `previous_state` instead.
 */
class MetricFunction {
    friend class MetricManager;

    // Set by the manager: this tick's reward values, and each of `reward_inputs()`'s row in them (-1 when no entry has
    // that name). Neither is episode state; the metric stays stateless.
    const reward::RewardTickValues* reward_values_ = nullptr;
    std::vector<int> reward_slots_;

protected:
    /**
     * @brief What the reward entry named `reward_inputs()[input]` returned for `agent` this tick, before its weight
     * and `RewardOptions`. Rewards run before metrics within a tick, so it's the same tick's value.
     *
     * @return The value, or nothing when no reward entry has that name (or `input` is out of range).
     */
    [[nodiscard]] std::optional<float> reward_value(size_t input, const env::AgentMeta& agent) const;

public:
    virtual ~MetricFunction() = default;

    /**
     * @brief Names of the reward entries this metric reads with `reward_value`, so it can count what a reward judges
     * (a shot, a save) without computing it again. Only these entries are recorded each tick. Empty by default.
     */
    [[nodiscard]] virtual std::vector<std::string> reward_inputs() const { return {}; }

    /**
     * @brief Computes the metric value for a specific agent at the current sim tick.
     * 
     * @param agent The agent receiving the metric evaluation.
     * @param current_state The current tick state.
     * @param previous_state The previous tick state.
     * @return The tick's value, or nothing to leave this tick out of the average.
     */
    virtual std::optional<double> get_metric(
        const env::AgentMeta& agent, 
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) const = 0;

    [[nodiscard]] virtual std::unique_ptr<MetricFunction> clone() const = 0;
};

// Telemetry accumulated for a metric over learner agent ticks.
struct MetricTotals {
    // Sum of the values returned.
    double value = 0.0;
    // Ticks that returned a value.
    uint64_t count = 0;
};

/**
 * @brief Where a metric entry is computed. Metrics run every tick for every measured agent, so leaving them out of envs
 * where they can't apply, or measuring them in a share of the envs, saves their cost there.
 */
struct MetricOptions {
    // Team sizes {blue, orange} of the match layouts the entry is computed in, each matching either way round ({1, 2}
    // covers 1v2 and 2v1). Empty: every layout. Other envs never call it, which is how to log a metric per layout.
    std::vector<std::pair<size_t, size_t>> layouts = {};
    // Share of each layout's envs that compute the entry, in (0, 1], spread evenly over its self-play envs and over its
    // PFSP envs. Unset: the config's `metric_env_share` (1 by default, every env).
    std::optional<float> env_share = std::nullopt;

    /**
     * @brief Whether the entry is computed in a `blue` v `orange` layout.
     */
    [[nodiscard]] bool applies_to(size_t blue, size_t orange) const {
        if (layouts.empty()) return true;
        for (const auto& [a, b] : layouts) {
            if ((a == blue && b == orange) || (a == orange && b == blue)) return true;
        }
        return false;
    }
};

struct MetricEntry {
    std::string name;
    util::ClonePtr<MetricFunction> function;
    MetricOptions options;
    MetricTotals pending;

    MetricEntry(std::string n, std::unique_ptr<MetricFunction> f, MetricOptions o = {})
        : name(std::move(n)), function(std::move(f)), options(std::move(o)) {}
};

// Whether the env at `rank` among the `group_size` envs of its layout computes an entry measured in a `share` of 
// them: max(1, round(share x group_size)) envs, spread evenly over the ranks.
[[nodiscard]] bool metric_env_sampled(size_t rank, size_t group_size, float share);

/**
 * @brief Checks metric entries' options. Throws `std::invalid_argument` on a share outside (0, 1] (`default_share`
 * or an entry's) or a layout with an empty team.
 *
 * @param metrics The metric entries to check.
 * @param default_share The config's `metric_env_share`.
 * @param layouts Team sizes {blue, orange} of the match layouts that get envs.
 * @return Warnings for entries that are valid but likely misconfigured, such as layouts that no env plays.
 */
[[nodiscard]] std::vector<std::string> validate_metric_entries(
    const std::vector<MetricEntry>& metrics,
    float default_share,
    const std::vector<std::pair<size_t, size_t>>& layouts
);

// Computes an env's metrics for learner agents and accumulates their telemetry.
// The class methods are called in the order of: `set_metrics` -> `select` -> `bind_rewards` at setup, `reset` each 
// episode, then each tick `calculate_metrics` per agent and `update_previous_state`.
class MetricManager {
private:
    std::vector<MetricEntry> metrics_;
    // Indices of the entries this env computes (`select`); all of them until then.
    std::vector<size_t> active_;
    ffi::ArenaState previous_state_;
    std::unordered_map<std::string, MetricTotals> telemetry_breakdown_;

public:
    MetricManager() = default;

    // Deep-copies the entries and resets their telemetry. Every entry is active until `select()`.
    void set_metrics(const std::vector<MetricEntry>& metrics);

    // Keeps the entries this env computes: those whose layouts include `blue` v `orange` and whose share samples this 
    // env, the `rank`-th of the `group_size` envs of its layout. The rest keep their telemetry entry with no ticks. 
    // Call `bind_rewards()` afterwards.  
    void select(size_t blue, size_t orange, size_t rank, size_t group_size, float default_share);

    [[nodiscard]] size_t active_count() const { return active_.size(); }

    // Asks rewards to record the entries the active metrics read through `reward_inputs()`. Call after the rewards are set
    void bind_rewards(reward::RewardManager& rewards);

    // Starts an episode with its initial state as the previous state.
    void reset(const ffi::ArenaState& initial_state);

    void calculate_metrics(const env::AgentMeta& agent, const ffi::ArenaState& current_state, bool track_telemetry = true,
                           const reward::RewardTickValues* reward_values = nullptr);

    void update_previous_state(const ffi::ArenaState& arena_state);

    // Publishes the totals accumulated since the last call and begins new ones.
    void update_telemetry();

    // Totals as of the last `update_telemetry()`.
    [[nodiscard]] const std::unordered_map<std::string, MetricTotals>& get_telemetry() const {
        return telemetry_breakdown_;
    }
};

} // namespace buta_ppo::metric