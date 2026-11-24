// buta-ppo/src/env/vec_env.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "env/episode_limits.hpp"
#include "state/state_setter.hpp"
#include "reward/reward_manager.hpp"
#include "metric/metric_manager.hpp"
#include "rl/pfsp.hpp"
#include "external/external_bot.hpp"
#include "util/worker_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <torch/torch.h>

namespace buta_ppo::rl  { struct MatchDistribution; }
namespace buta_ppo::env { class RocketSimEnv; }

namespace buta_ppo::env {

// Every row's obs and action mask after a reset. Views of the batched buffers, overwritten by the next step.
struct BatchedResetResult {
    torch::Tensor observations;
    torch::Tensor action_masks;
};

// A step's results, one row per agent. Views of the batched buffers, overwritten by the next step. Envs whose episode
// ended are already reset, so their rows of `observations` and `action_masks` start the next episode, and
// `terminal_observations` holds the obs they ended on. It's only written for truncations, which the rollout
// bootstraps from.
struct BatchedStepResult {
    torch::Tensor observations;
    torch::Tensor action_masks;
    torch::Tensor rewards;
    torch::Tensor terminated; // 1 where a goal ended the agent's episode this step.
    torch::Tensor truncated;  // 1 where a limit cut it short.
    torch::Tensor terminal_observations;
};

// A contiguous range of batched rows.
struct RowRange {
    size_t begin = 0;
    size_t count = 0;
};

/**
 * @brief A contiguous range of envs that can be stepped on its own, and the batched rows of its agents.
 *
 * Learner rows of all groups come first in the batched buffers, in group order, so each group's learner rows
 * are contiguous and the learner rows of every group together are rows [0, learner agents). The opponent rows
 * of PFSP envs follow, grouped by env group and then by opponent slot.
 */
struct EnvGroup {
    size_t env_begin = 0;
    size_t env_end = 0;
    size_t learner_begin = 0;
    size_t learner_end = 0;

    // This group's opponent rows for each opponent slot. Empty when PFSP is disabled.
    std::vector<RowRange> opponent_slots{};

    [[nodiscard]] size_t learner_count() const { return learner_end - learner_begin; }
};

/**
 * @brief How episodes ended across all envs.
 */
struct EpisodeCounts {
    uint32_t goals = 0;
    uint32_t no_touch_truncations = 0;   // No car touched the ball for too long.
    uint32_t time_limit_truncations = 0; // The match time limit ran out.
};

/**
 * @brief How expensive the envs were to step, summed across all envs.
 */
struct EnvCostCounts {
    uint64_t env_steps = 0;
    double step_seconds = 0.0;  // Worker time spent stepping envs, including resets and copying out the results.
    uint64_t touch_ticks = 0;   // Ticks in which any car touched the ball.
    uint64_t repredictions = 0; // Full ball predictions, mostly after touches.
};

/**
 * @brief Episode results of PFSP matches from the learner's side. Truncated episodes aren't counted.
 */
struct PFSPOutcome {
    uint32_t wins = 0;
    uint32_t losses = 0;
};

/**
 * @brief The training envs: steps every `RocketSimEnv` on a worker pool and gathers the results into pinned batched
 * buffers, one row per agent, that the rollout reads directly. The buffers are never reallocated, since the rollout's
 * CUDA graphs read them by address.
 *
 * Rows are ordered by role, not by env: the learner rows of every group first (rows [0, learner agents)), then the
 * PFSP opponents' rows by group and slot. `agent_rows_` maps each env's agents to their rows. The envs are split into
 * two groups, so one steps on the workers (`step_async`) while the main thread runs the other's inference. An env
 * whose episode ends is reset by its worker right away.
 */
class VecEnv {
private:
    size_t num_envs_;
    std::vector<size_t> env_agent_counts_;
    size_t single_obs_size_;
    size_t action_space_size_;
    size_t total_agents_;
    size_t learner_agents_;

    // Batched row of each env's agents, in env order. Env i's agents start at `env_agent_offsets_[i]`.
    std::vector<uint32_t> agent_rows_;
    std::vector<size_t> env_agent_offsets_;

    // Per-env scratch for gathering an env's actions from its rows. Indexed like `agent_rows_`.
    std::vector<int> env_actions_;

    // PFSP state per env. Envs that aren't PFSP have no opponent team and a slot of -1.
    size_t num_opponent_slots_ = 0;
    std::vector<std::optional<ffi::Team>> env_opponent_team_;
    std::vector<int> env_opponent_slot_;
    // Written only by the worker stepping the env.
    std::vector<PFSPOutcome> env_outcomes_;
    std::vector<EpisodeCounts> env_episode_counts_;
    std::vector<EnvCostCounts> env_cost_counts_; // Only steps and step time, the env counts the rest.

    std::vector<std::unique_ptr<RocketSimEnv>> envs_;
    std::unordered_map<std::string, reward::RewardTotals> aggregate_reward_breakdown_;
    std::unordered_map<std::string, metric::MetricTotals> aggregate_metric_breakdown_;

    torch::Tensor batched_obs_;
    torch::Tensor batched_action_masks_;
    torch::Tensor batched_rewards_;
    torch::Tensor batched_terminated_;
    torch::Tensor batched_truncated_;
    torch::Tensor batched_terminal_obs_;

    // Env groups for pipelined stepping. Two groups when there are at least 2 envs, otherwise one.
    std::vector<EnvGroup> groups_;
    bool group_in_flight_ = false;
    size_t in_flight_group_ = 0;

    // The batched actions of the step being run. Written by the main thread before each step batch.
    const int* current_actions_ptr_ = nullptr;

    // The workers' tasks, built once so dispatching a batch doesn't allocate.
    util::WorkerPool::Task reset_task_;
    util::WorkerPool::Task step_task_;

    // Last, so the workers are stopped before anything they use is destroyed.
    util::WorkerPool pool_;

    // Steps one env with its actions from the current batched actions and writes its results to its rows. Run by the
    // workers. Resets the env when its episode ended.
    void step_env(size_t env_idx);

    // Wakes the workers to run `task` on envs [env_begin, env_end). Returns immediately.
    void dispatch(const util::WorkerPool::Task& task, const int* batched_actions, size_t env_begin, size_t env_end);

    // Blocks until the workers have finished the dispatched batch.
    void wait_for_workers();

    // Scatters an env's per-agent obs and action masks into its agents' rows of the batched buffers.
    void write_obs_and_masks(size_t env_idx, const std::vector<float>& obs, const std::vector<float>& masks);

    // The rows of the batched step buffers belonging to a range of rows.
    [[nodiscard]] BatchedStepResult step_result_rows(size_t row_begin, size_t row_count) const;

    // Throws if an env group is stepping, naming `caller`.
    void require_idle(const char* caller) const;

public:
    VecEnv(
        size_t num_envs,
        const std::vector<rl::MatchDistribution>& match_distributions,
        const std::vector<state::StateSetterDistribution>& setter_distributions,
        const std::vector<reward::RewardEntry>& reward_entries,
        const std::vector<metric::MetricEntry>& metric_entries,
        size_t num_threads,
        int ticks_per_step = 8,
        const EpisodeLimits& episode_limits = {},
        size_t max_players_per_team = 4,
        bool render = false,
        const rl::PFSPConfig& pfsp_cfg = {},
        const std::vector<int>& worker_cpus = {},
        const std::vector<external::ExternalSide>& external_sides = {},
        float metric_env_share = 1.0f
    );

    ~VecEnv();

    // Resets every env. Only the obs and masks are fresh: rewards, dones and terminal obs keep the last step's values.
    [[nodiscard]] BatchedResetResult reset();

    /**
     * @brief Render only: acts on the viewer's keys for the single env. Its reset key (Backspace) starts a new episode
     * from the state setters, and its launch key (F4) replays the latest episode's start state.
     *
     * @return The batched obs and masks after the reset, if a key reset the env.
     */
    [[nodiscard]] std::optional<BatchedResetResult> handle_viewer_keys();

    // Steps every env with `batched_actions` (one per row, opponent rows included) and waits for them. Render uses it;
    // training pipelines the two groups with `step_async` and `wait`.
    [[nodiscard]] BatchedStepResult step(const int* batched_actions);

    /**
     * @brief Starts stepping one env group and returns immediately, so the caller can work while it runs.
     *
     * Only one group can be in flight at a time. The caller must not touch the group's rows of the batched
     * buffers until `wait` returns. Other groups' rows are safe to read and write in the meantime.
     *
     * @param group The group to step.
     * @param batched_actions The actions for ALL rows. Only the rows of this group's agents are read.
     */
    void step_async(size_t group, const int* batched_actions);

    /**
     * @brief Blocks until the group started by `step_async` has finished stepping.
     *
     * @return That group's learner rows of the batched step buffers.
     */
    [[nodiscard]] BatchedStepResult wait();

    /**
     * @brief Sums how expensive the envs were to step since the last call, then clears the counts.
     *
     * Must not be called while an env group is stepping.
     */
    [[nodiscard]] EnvCostCounts collect_cost_counts();

    /**
     * @brief Switches every env to the benchmark's heavy workload, or back. See `RocketSimEnv::set_heavy_workload`.
     *
     * Must not be called while an env group is stepping.
     */
    void set_heavy_workload(bool enabled);

    // Sums every env's reward and metric totals since the last call into `get_reward_breakdown` and
    // `get_metric_breakdown`. Must not be called while an env group is stepping.
    void update_telemetry_breakdowns();

    /**
     * @brief Sums the PFSP episode results per opponent slot since the last call, then clears them.
     *
     * Must not be called while an env group is stepping.
     *
     * @return The results of each opponent slot. Empty when PFSP is disabled.
     */
    [[nodiscard]] std::vector<PFSPOutcome> collect_pfsp_outcomes();

    /**
     * @brief Sums how episodes ended across all envs since the last call, then clears the counts.
     *
     * Must not be called while an env group is stepping.
     */
    [[nodiscard]] EpisodeCounts collect_episode_counts();

    [[nodiscard]] const std::unordered_map<std::string, reward::RewardTotals>& get_reward_breakdown() const {
        return aggregate_reward_breakdown_;
    }
    [[nodiscard]] const std::unordered_map<std::string, metric::MetricTotals>& get_metric_breakdown() const {
        return aggregate_metric_breakdown_;
    }
    [[nodiscard]] const std::vector<EnvGroup>& get_groups() const { return groups_; }
    // Every agent's row, which is the row count of the batched buffers and the batched actions.
    [[nodiscard]] size_t get_total_agents() const { return total_agents_; }
    // Agents controlled by the learning policy. Their rows are [0, learner agents).
    [[nodiscard]] size_t get_learner_agents() const { return learner_agents_; }
    [[nodiscard]] size_t get_num_opponent_slots() const { return num_opponent_slots_; }
    [[nodiscard]] size_t get_single_obs_size() const { return single_obs_size_; }
    [[nodiscard]] size_t get_action_space_size() const { return action_space_size_; }
    // Envs that compute at least one metric entry, and the fewest and most entries an env computes.
    struct MetricSampling { size_t measuring_envs = 0, min_active = 0, max_active = 0; };
    [[nodiscard]] MetricSampling get_metric_sampling() const;
};

} // namespace buta_ppo::env
