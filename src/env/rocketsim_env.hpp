// buta-ppo/src/env/rocketsim_env.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "env/episode_limits.hpp"
#include "obs/default_obs.hpp"
#include "reward/reward_manager.hpp"
#include "action/default_action.hpp"
#include "state/state_setter.hpp"
#include "metric/metric_manager.hpp"
#include "external/external_bot.hpp"

#include <chrono>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>
#include <cstdint>
#include <random>
#include <string>
#include <cstddef>
#include <utility>

namespace buta_ppo::env {

/**
 * @brief Struct housing the result of resetting the env.
 */
struct ResetResult {
    const std::vector<float>& observations;
    const std::vector<float>& action_masks;
};

/**
 * @brief Counts of the events that make an env expensive to step, for telemetry.
 */
struct BallCostCounts {
    uint64_t touch_ticks = 0;   // Ticks in which any car touched the ball.
    uint64_t repredictions = 0; // Full ball predictions, mostly after touches.
};

/**
 * @brief Struct housing the result of a step.
 * 
 */
struct StepResult {
    // Every agent's observations.
    const std::vector<float>& observations;
    // Every agent's action_masks.
    const std::vector<float>& action_masks;
    // Every agent's accumulated rewards.
    const std::vector<float>& rewards;
    // If a terminal state was triggered.
    bool is_terminated;
    // If blue scored the goal that terminated the episode. Only meaningful when `is_terminated`.
    bool blue_scored;
    // If a truncation state was triggered.
    bool is_truncated;
    // If the truncation was from no car touching the ball for too long, rather than the match time limit.
    // Only meaningful when `is_truncated`.
    bool no_touch_truncated;
    // Ticks elapsed this step. Can be lower if a terminal/truncation state was triggered.
    int ticks_elapsed;
};

/**
 * @brief Helper struct to consolodate agent info that is needed in numerous locations.
 */
struct AgentMeta {
    uint32_t car_id;
    ffi::Team team;
};

/**
 * @brief Core wrapper managing simulation execution, buffer allocation, and state capture.
 */
class RocketSimEnv {
private:
    ffi::ArenaPtr arena_;
    ffi::ArenaPtr pristine_arena_; // The arena before it played, taken by the first `reseed`. Empty until then.
    ffi::ArenaState arena_state_;

    std::vector<AgentMeta> agents_;

    // The team controlled by a past policy in a PFSP match, whose rewards are left out of the telemetry.
    std::optional<ffi::Team> opponent_team_;
    // Players per team, {blue, orange}, for the metric entries' layouts.
    size_t team_players_[2] = {0, 0};

    std::vector<float> obs_buffer_;
    std::vector<float> action_mask_buffer_;
    std::vector<float> reward_buffer_;
    std::vector<bool> agent_x_inverted_;

    std::vector<state::StateSetterDistribution> setters_;
    std::discrete_distribution<size_t> setter_selector_;
    std::mt19937 rng_;
    std::mt19937 replay_rng_; // Render only: `rng_` as the latest reset started, for `replay_reset`.

    int ticks_per_step_;
    size_t single_obs_size_;
    size_t action_space_size_;
    EpisodeLimits limits_;
    int ticks_since_last_touch_ = 0;
    uint64_t touch_ticks_ = 0; // Since the last `take_ball_cost_counts`.
    int match_ticks_ = 0;

    obs::DefaultObs obs_builder_;
    reward::RewardManager reward_manager_;
    action::DefaultAction action_parser_;
    metric::MetricManager metric_manager_;

    bool render_;
    // Render's tick schedule (`pace_render_tick`): when it started, and the ticks played on it since.
    std::chrono::steady_clock::time_point render_schedule_start_{};
    int64_t render_schedule_ticks_ = 0;
    bool heavy_workload_ = false; // Benchmark only, see `set_heavy_workload`.

    /**
     * @brief An external bot and the agents it drives, with scratch for batching their inference.
     */
    struct ExternalGroup {
        std::shared_ptr<external::ExternalBot> bot;
        std::vector<size_t> agents;
        std::vector<size_t> deciding; // The agents deciding this step.
        std::vector<float> obs;
        std::vector<float> decisions;
        // Lockstep play: decisions asked for and not set yet, whose obs and decisions are the first in `obs` and
        // `decisions`, and the most a lockstep call can ask for.
        size_t pending = 0;
        size_t max_pending = 0;
    };
    std::vector<ExternalGroup> external_groups_;

    // Lockstep play: every decision asked for and not set yet, in the order asked, which is the order they're set in.
    struct PendingDecision {
        size_t group;
        size_t agent;
        size_t slot; // In its group's buffers.
    };
    std::vector<PendingDecision> pending_;
    // Most packets a lockstep call plays: the external controllers' shortest `decision_delay`, at least 1.
    int lockstep_window_ = 1;
    // Per agent. Agents with a controller are driven by an external bot and ignore the policy's actions.
    std::vector<std::unique_ptr<external::ExternalController>> controllers_;

    // The kickoff countdown, 3 seconds in game.
    static constexpr int KICKOFF_COUNTDOWN_TICKS = 360;
    // The frozen ticks before the first episode, within which each external bot joins at its own random tick.
    static constexpr int JOIN_WINDOW_TICKS = 120;
    bool kickoff_pause_ = false;     // RLBot's `is_kickoff_pause`, for the external bots.
    bool external_started_ = false;  // Whether the external bots have played an episode yet.
    // Per agent: packets an external bot still waits before it joins and starts getting them. Only before the first episode.
    std::vector<int> join_ticks_;

    // The frozen packets the external bots get before the episode's first tick, set up by `begin_frozen_packets`.
    int frozen_packets_left_ = 0;
    int join_packets_left_ = 0; // Of those, the first ones are the join window.
    bool frozen_kickoff_ = false;

    /**
     * @brief Plays the external bots through what they'd get before the episode's first tick in game: the frozen
     * countdown if it's a kickoff, and before the first episode, frozen ticks in which each joins at its own random tick.
     */
    void start_external_episode();

    /**
     * @brief Sets up the frozen packets `start_external_episode` plays: draws the join ticks before the first
     * episode, and counts the join window and, at a kickoff, the countdown.
     */
    void begin_frozen_packets();

    /**
     * @brief Bookkeeping after each frozen packet: the join window's countdown to each bot's join, and "go" (the
     * kickoff pause starts) after the last one.
     */
    void end_frozen_packet();

    /**
     * @brief Gives every joined external controller the current packet, decides for those that want it, and gets their
     * controls.
     *
     * @param apply_controls Whether to set the controls on the cars. Off while the cars are frozen.
     */
    void run_external_packet(bool apply_controls);

    /**
     * @brief Gets a decision for every external controller that wants one, batched per bot.
     */
    void decide_external();

    /**
     * @brief Lockstep play's first half of a packet: gives every joined controller the packet, and asks for the
     * decisions of those that want one, building their obs into their group's buffers.
     */
    void request_external_decisions();

    /**
     * @brief Sets every pending decision, from the groups' decisions, in the order they were asked for.
     */
    void set_pending_decisions();

    /**
     * @brief Gets every joined controller's controls for the packet, setting them on the cars if `apply_controls`.
     */
    void tick_external(bool apply_controls);

    /**
     * @brief Sets the lockstep window from the controllers, and sizes the groups' buffers for a window's decisions.
     */
    void size_lockstep_buffers();

    /**
     * @brief Whether the agent is driven by an external bot that has joined the match.
     */
    [[nodiscard]] bool external_joined(size_t agent) const {
        return controllers_[agent] && (join_ticks_.empty() || join_ticks_[agent] == 0);
    }

    /**
     * @brief What a step has seen so far, tick by tick.
     */
    struct StepProgress {
        int ticks_elapsed = 0;
        bool terminated = false;
        bool truncated = false;
        bool no_touch_truncated = false;
        bool blue_scored = false;
    };
    StepProgress lockstep_progress_; // The step `lockstep_ticks` is playing.
    int lockstep_tick_ = 0;

    /**
     * @brief Sets the policy agents' controls from their actions. External agents set their own.
     */
    void apply_actions(const int* actions);

    /**
     * @brief Puts the arena in a new episode's start state and resets the episode's counters and managers.
     */
    void reset_episode_state();

    /**
     * @brief Steps the arena one tick, after the controls are set: rewards, metrics, touches, and whether the episode
     * ended on this tick, recorded in `progress`. Returns true when it ended.
     */
    bool advance_tick(int tick, StepProgress& progress);

    /**
     * @brief Render only: waits until the tick just played is due in real time, 1/120 s after the one before it.
     */
    void pace_render_tick();

    /**
     * @brief Builds every agent's obs and action mask from the current state.
     */
    void build_all_obs();

    /**
     * @brief Ends a step: applies the reward options and builds the obs.
     */
    [[nodiscard]] StepResult finish_step(const StepProgress& progress);

    /**
     * @brief Controls for a scripted car that chases the ball, used by the benchmark's heavy workload.
     */
    [[nodiscard]] ffi::CarControls chaser_controls(const ffi::CarState& car) const;

    /**
     * @brief Wrapper method to grab the car controls for an action given by the action parser in this env.
     * 
     * @param action_idx The action parser's discrete action lookup table idx.
     * @return ffi::CarControls The decoded car controls for this action.
     */
    ffi::CarControls decode_action(size_t action_idx);

public:
    explicit RocketSimEnv(
        const std::vector<ffi::Team>& match_layout,
        const std::vector<state::StateSetterDistribution>& setters,
        const std::vector<reward::RewardEntry>& rewards,
        const std::vector<metric::MetricEntry>& metrics,
        int ticks_per_step = 8,
        const EpisodeLimits& limits = {},
        size_t max_players_per_team = 3,
        uint32_t seed = std::random_device{}(),
        bool render = false,
        std::optional<ffi::Team> opponent_team = std::nullopt,
        const std::vector<external::ExternalSide>& external_sides = {}
    );

    /**
     * @brief Add an agent to the env.
     * 
     * @param team The team to assign them.
     * @return The agent's ID.
     */
    uint32_t add_agent(ffi::Team team);

    /**
     * @brief Reset the episode.
     * 
     * @return The result of the reset in the new arena state.
     */
    [[nodiscard]] ResetResult reset();

    /**
     * @brief Render only: resets to the latest reset's start state again, from the same setter with the same random
     * draws. The obs's mirroring and car slot order, and where demolished cars respawn, are drawn anew, so the play
     * that follows can differ.
     */
    [[nodiscard]] ResetResult replay_reset();

    /**
     * @brief Render only: the viewer's key requests since the last call (`ffi::VIS_ACTION_*` bits), which it clears.
     */
    [[nodiscard]] uint8_t take_vis_actions() { return ffi::take_vis_actions(arena_); }

    /**
     * @brief Step environment and update obs and reward buffers for collection.
     * 
     * @param actions Pointer to the actions to be taken in this step for the agents.
     * @return The result of the step.
     */
    [[nodiscard]] StepResult step(const int* actions);

    /**
     * @brief One external bot's decisions asked for during lockstep play and not set yet.
     */
    struct ExternalBatch {
        external::ExternalBot* bot = nullptr;
        size_t num_cars = 0;       // In the match, for the bot's obs and inference.
        size_t count = 0;          // Decisions asked for. Their obs are back to back in `obs`.
        const float* obs = nullptr;
        float* decisions = nullptr; // Where the caller writes their `count` decisions, in the same order.
    };

    /**
     * @brief Lockstep play, for evaluation: the external bots don't run their own inference, so a caller can batch it
     * across envs. Between lockstep calls, the caller reads `external_batch` for each group, the decisions the bots
     * asked for during the last call, and writes them; the next call sets them and carries on. A call plays at most
     * `lockstep_window` packets, the bots' shortest `decision_delay`, so many packets' inference runs at once
     * (`lockstep_packets` says how many the next call can play). Decisions are asked for after a packet's tick, so one
     * asked for during a call is set at most `lockstep_window` - 1 packets late, within the delay. Games play out
     * exactly as with `reset` and `step`, which run inference at every packet themselves.
     *
     * `lockstep_reset` starts an episode like `reset`, except every external bot gets a fresh controller that joins
     * the match anew (at a tick drawn from the env's random number generator), so with `reseed` before it, every
     * game is the same. It returns the frozen packets to play before the first step (the join window, and the
     * countdown at a kickoff), played by `lockstep_frozen` calls; the one that plays the last returns the reset's
     * result. Then each step is a `lockstep_begin_step` and `lockstep_ticks` calls until one returns the step's result.
     */
    [[nodiscard]] int lockstep_reset();
    [[nodiscard]] std::optional<ResetResult> lockstep_frozen(int packets);
    void lockstep_begin_step(const int* actions);
    [[nodiscard]] std::optional<StepResult> lockstep_ticks(int ticks);
    [[nodiscard]] int lockstep_window() const { return lockstep_window_; }
    // The most packets the next lockstep call can play: 1 in the join window, since a bot that just joined uses its
    // first decision right away, then `lockstep_window`.
    [[nodiscard]] int lockstep_packets() const { return join_packets_left_ > 0 ? 1 : lockstep_window_; }
    // The most decisions an external group can ask for in one lockstep call.
    [[nodiscard]] size_t lockstep_max_decisions(size_t group) const { return external_groups_.at(group).max_pending; }

    [[nodiscard]] size_t num_external_groups() const { return external_groups_.size(); }
    [[nodiscard]] ExternalBatch external_batch(size_t group);

    /**
     * @brief Hands an external group's cars to another bot with the same obs and decision sizes, e.g. the same network
     * with other options. It takes over at the next `lockstep_reset`, which gives its cars fresh controllers.
     */
    void set_external_bot(size_t group, std::shared_ptr<external::ExternalBot> bot);

    /**
     * @brief Switches the env to the benchmark's heavy workload, or back.
     *
     * Every car is driven by a scripted ball-chaser instead of its actions, and the ball is repredicted at least every
     * few steps. Together they cost about as much as a bot that keeps contact with the ball, the most expensive case,
     * and behave the same on every machine. The policy still runs, so its actions are computed and then ignored.
     */
    void set_heavy_workload(bool enabled);

    /**
     * @brief Measures the metric entries in a share of the envs (`MetricOptions::env_share`, `RunnerConfig::
     * metric_env_share`): this env computes an entry when its rank among the `group_size` envs of its layout is one of
     * those the entry's share picks (`metric::metric_env_sampled`). Entries whose layouts don't include this env's are
     * left out from the start, with or without this. Without a call, every applicable entry is computed.
     *
     * @param rank This env's index among the envs of its layout.
     * @param group_size The number of envs of its layout.
     * @param default_share The share for entries without their own.
     */
    void set_metric_sampling(size_t rank, size_t group_size, float default_share);

    /**
     * @brief How many metric entries this env computes.
     */
    [[nodiscard]] size_t active_metric_count() const { return metric_manager_.active_count(); }

    /**
     * @brief Restarts the env as if it had just been built with `seed`, so the episodes after the next reset play out
     * the same every time given the same actions. Evaluation uses it to replay the same games on the same envs.
     *
     * The arena itself is restored to a copy taken at the first call, so call it before the env plays. RocketSim 0.3's
     * reset leaves some state from earlier games in the arena, which changes later play.
     */
    void reseed(uint32_t seed) {
        if (!pristine_arena_) {
            pristine_arena_ = ffi::clone_arena(arena_);
        } else {
            ffi::copy_arena(arena_, pristine_arena_);
        }
        rng_.seed(seed);
        obs_builder_.reseed(seed);
        ffi::seed_arena_rng(arena_, seed);
    }

    /**
     * @brief Ball touch ticks and full ball repredictions since the last call, then clears them.
     */
    [[nodiscard]] BallCostCounts take_ball_cost_counts() {
        return { std::exchange(touch_ticks_, 0), obs_builder_.take_repredictions() };
    }

    /**
     * @brief Update the internal reward manager's telemetry.
     */
    void update_reward_telemetry() {
        reward_manager_.update_telemetry();
    }

    /**
     * @brief Update the internal metric manager's telemetry.
     */
    void update_metric_telemetry() {
        metric_manager_.update_telemetry();
    }

    [[nodiscard]] const std::unordered_map<std::string, reward::RewardAccumulation>& get_reward_telemetry() const { return reward_manager_.get_telemetry(); }
    [[nodiscard]] const std::unordered_map<std::string, metric::MetricAccumulation>& get_metric_telemetry() const { return metric_manager_.get_telemetry(); }
    [[nodiscard]] size_t get_obs_size() const { return single_obs_size_; }
    [[nodiscard]] size_t get_action_space_size() const { return action_space_size_; }
};

}; // namespace buta_ppo::env