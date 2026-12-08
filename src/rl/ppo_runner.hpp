// buta-ppo/src/rl/ppo_runner.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "ppo_trainer.hpp"
#include "actor_critic.hpp"
#include "pfsp.hpp"
#include "state/state_setter.hpp"
#include "reward/reward_manager.hpp"
#include "metric/metric_manager.hpp"
#include "env/episode_limits.hpp"
#include "external/external_bot.hpp"
#include "gauntlet.hpp"

#include <torch/torch.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace buta_ppo::env { class VecEnv; struct BatchedStepResult; }
namespace buta_ppo::rl  { class RolloutBuffer; class OpponentPool; }
namespace buta_ppo::util { class EventFileWriter; }

namespace buta_ppo::rl {

/**
 * @brief A match layout, players per team, and its share of the envs. Envs are split between layouts in proportion
 * to `weight` (see `compute_env_counts`).
 */
struct MatchDistribution {
    size_t blue_players = 1;
    size_t orange_players = 1;
    float weight = 1.0f;

    [[nodiscard]] size_t total_players() const {
        return blue_players + orange_players;
    }

    // Blue cars first, the order the envs add them in.
    [[nodiscard]] std::vector<ffi::Team> to_team_layout() const {
        std::vector<ffi::Team> layout;
        layout.reserve(total_players());
        layout.insert(layout.end(), blue_players, ffi::Team::Blue);
        layout.insert(layout.end(), orange_players, ffi::Team::Orange);
        return layout;
    }
};

/**
 * @brief The values one TensorBoard write logged, by tag (see docs/telemetry.md), for `RunnerConfig::stop_condition`.
 */
struct TelemetryPoint {
    int64_t steps = 0;        // The lifetime steps it was logged at.
    // The steps a log window covered: its counts (`Episode/Goals`, the truncations, `PFSP/Games`) are totals over them.
    // 0 for an evaluation's values (`Skill/`).
    int64_t window_steps = 0;
    std::unordered_map<std::string, double> values;

    /**
     * @brief The value logged under `tag`, if this write logged one.
     */
    [[nodiscard]] std::optional<double> find(const std::string& tag) const {
        const auto it = values.find(tag);
        return it == values.end() ? std::nullopt : std::optional<double>(it->second);
    }
};

struct RunnerConfig;

/**
 * @brief Decides from telemetry whether training should stop. Returns the reason to stop, or `nullopt` to carry on.
 *
 * Gets the values just logged and the config training runs with (its reward entries, `ppo_cfg.gae_gamma`).
 */
using StopCondition = std::function<std::optional<std::string>(const TelemetryPoint&, const RunnerConfig&)>;

/**
 * @brief Everything a training run is configured with, set in `main.cpp`. The defaults are a starting point, not
 * tuned values. `setter_distributions` has no default and must be set.
 */
struct RunnerConfig {
    // Names the checkpoints (`<bot_name>_<steps>/`), the PFSP pool and eval directories, and the event file.
    std::string bot_name = "default";
    // Instead of training, plays one env in the RocketSim visualizer (docs/visualizer.md).
    bool render = false;

    // Render only: external bots (see `src/external/bots.hpp`) that drive a whole team instead of the policy, e.g.
    // `{{create_nexto_bot("src/external/nexto/nexto-model.pt"), ffi::Team::Orange}}`. Teams not listed play the policy.
    std::vector<external::ExternalSide> render_external_bots = {};

    // Render only: the policy plays its most likely action, as the deployed bot does, instead of sampling like in
    // training.
    bool render_best_action = true;

    // Render only: the state setters episodes start from instead of `setter_distributions`, e.g. just a new setter
    // to look at with the viewer's keys (docs/visualizer.md). Empty uses `setter_distributions`.
    std::vector<state::StateSetterDistribution> render_setter_distributions = {};

    // Instead of training, measures thread counts, CPU pinning and env counts on this machine and prints the fastest
    // as config values to paste in. It runs this config's match layouts and network with fresh weights, under a light
    // workload (a fresh policy, mostly airborne) and a heavy one (scripted cars chasing the ball, like a bot that keeps
    // touching it), since a bot's speed swings between the two as it learns. Nothing is loaded, saved, or logged.
    bool benchmark = false;

    // Instead of training, calibrates the Nexto ladder precisely (`eval_cfg.nexto_calibration_bank_size` and
    // `nexto_calibration_rungs_above`; about 15 minutes with the defaults). With the default kickoff jitter and game
    // cap it regenerates the shipped ladder, only needed after changing Nexto's model, the ladder's rungs or the eval
    // kickoff setter. With other values, which get a quick, rougher ladder at startup by themselves, it writes a
    // precise one to `<checkpoint dir>/nexto_ladder.txt`, where evaluation looks for it. A changed
    // `eval_cfg.nexto_ladder_path` is written instead. A new ladder restarts the Elo curve, so calibrate before
    // training with the new settings.
    bool calibrate_nexto_ladder = false;

    std::vector<MatchDistribution> match_distributions = {
        {1, 1, 1.0f}
    };

    // The state setters episodes start from, with their weights. Required.
    std::vector<state::StateSetterDistribution> setter_distributions;

    // Besides a goal, an episode ends when no car has touched the ball for this long, or when it has lasted this
    // long. Both are truncations, so the critic's value of the last state stands in for the rest of the episode.
    // 0 turns a limit off.
    float no_touch_timeout_seconds = 10.0f;
    float episode_time_limit_seconds = 150.0f;
    std::vector<reward::RewardEntry> reward_entries;
    std::vector<metric::MetricEntry> metric_entries = {};
    // Share of each match layout's envs that compute the metric entries, in (0, 1], spread evenly over its self-play
    // envs and its PFSP envs. An entry's `MetricOptions::env_share` overrides it. Metrics cost time every tick, so a
    // share cuts their cost about as much, and their curves then come from fewer agent ticks. 1 computes them in every
    // env.
    float metric_env_share = 1.0f;

    // Total envs. 0 picks the env count whose steps per agent come closest to target_steps_per_agent.
    // Workers take envs one at a time, so it doesn't need to divide by the thread count. Training needs at least 2.
    size_t num_envs = 0;
    // Env worker threads. 0 uses one per CPU in worker_cpus, or when it's empty, one per CPU this process may run on
    // except one left for the main thread.
    size_t num_threads = 0;

    // Optional CPU pinning, by logical CPU id (Linux: `lscpu -e`; Windows: Task Manager's CPU graph set to logical
    // processors). Empty leaves those threads unpinned.
    // Pinning can help only when the main thread limits the rollout, shown by a low `Performance/Rollout_Physics_Wait`
    // (about 0.1), by giving it a core of its own. On many CPUs it makes no difference, so compare with benchmark mode.
    // When physics is the limit (about 0.25 and up), taking CPUs away from the workers slows training down.
    std::vector<int> main_thread_cpus = {}; // The thread running inference and the step bookkeeping.
    std::vector<int> worker_cpus = {};      // The env worker threads, which share these CPUs.

    // The obs has slots for this many players per team, so a model plays any layout up to it. Stored in the model:
    // resuming with another value throws.
    size_t max_players_per_team = 3;
    // Physics ticks per action, 8 for 15 actions a second. Stored in the model, so the deployed bot uses it too.
    int ticks_per_step = 8;

    // Steps collected per update over all learner agents, rounded up to whole steps per agent.
    size_t target_steps_per_update = 50'000;
    // Each update's steps are split into this many minibatches, one optimizer step per minibatch and epoch. A
    // minibatch's size sets the GPU memory training needs, which depends on the GPU and the network: too large stops
    // with a CUDA out-of-memory error. Start with fewer steps per update and more minibatches, then work up. With
    // 12 GB of VRAM, 125'000 steps per update in 1 minibatch fit comfortably.
    size_t num_minibatches = 4;
    // The steps each learner agent collects per update (target_steps_per_update / learner agents). Sets the env count
    // when num_envs is 0. Fewer steps per agent means more envs, which is usually faster, but each update then learns
    // from shorter stretches of play. The benchmark aims its env counts at the resulting env count.
    size_t target_steps_per_agent = 100;

    // Lifetime steps between checkpoints saved during training. 0 only saves when training ends or is interrupted.
    int64_t steps_per_checkpoint = 100'000'000;

    // Lifetime steps between TensorBoard logs. Each log aggregates every update since the previous one.
    // 0 logs every update, as does any value below the actual steps per update.
    int64_t steps_per_log = 0;

    // TensorBoard's name for this run. TensorBoard names a run by its event file's directory under the log dir, so
    // the event file goes to `logs/<run_name>/<bot name>.tfevents`, and `tensorboard --logdir logs` shows every run
    // side by side. May have subdirectories ("mybot/run2"). Empty writes `logs/<bot name>.tfevents`, a run named
    // ".". Changing it starts a new event file; checkpoints don't depend on it.
    std::string run_name;

    // Lifetime steps to train up to. Training stops after the update that reaches them and saves a checkpoint, and a
    // start at or past them trains nothing. 0 trains until the update count given to `run` is used up or training is
    // stopped. Training plans (`training_plan.hpp`) set it to each stage's end.
    int64_t train_until_steps = 0;

    // Checks telemetry during training, to stop a run that went wrong while nobody was watching. Called after each
    // TensorBoard log (`steps_per_log`) and each evaluation. Returning a reason stops training as Ctrl+C does: the
    // update finishes and a checkpoint is saved, and a training plan ends there too. The reason is printed and appended
    // to `<bot name>.stops.txt` next to the event file (see `run_name`). Empty never stops.
    StopCondition stop_condition;

    ActorCriticConfig ac_cfg;
    PPOConfig ppo_cfg;
    PFSPConfig pfsp_cfg;
    EvalConfig eval_cfg;

    /**
     * @brief The total envs: `num_envs`, or the env count closest to `target_steps_per_agent` when it is 0.
     *
     * @throws std::invalid_argument If both are 0.
     */
    [[nodiscard]] size_t total_envs() const;
};

// Splits `target_total_envs` between the distributions by weight. The envs lost to rounding down go to the highest
// weight.
[[nodiscard]] std::vector<size_t> compute_env_counts(
    size_t target_total_envs,
    const std::vector<MatchDistribution>& distributions
);

// The learner agents that `envs` total envs get, as VecEnv lays them out. PFSP opponents aren't counted.
[[nodiscard]] size_t learner_agents_for(size_t envs, const RunnerConfig& config);

// The worker count `num_threads = 0` resolves to. Unpinned, one CPU is left for the main thread, which is slower when
// it has to share every CPU with workers.
[[nodiscard]] size_t auto_num_threads(const std::vector<int>& worker_cpus, size_t allowed_cpus);

// The lifetime steps of the bot's latest checkpoint in `dir`, the one training resumes from, or 0 without one.
[[nodiscard]] int64_t latest_checkpoint_steps(const std::string& dir, const std::string& bot_name);

/**
 * @brief Trains a bot from a `RunnerConfig`, or runs its render, benchmark or ladder calibration mode instead. Build
 * one and call `run`.
 */
class PPORunner {
private:
    RunnerConfig config_;
    torch::Device device_;
    env::EpisodeLimits episode_limits_; // The config's episode limits in physics ticks.

    std::unique_ptr<env::VecEnv> vec_env_;
    ActorCritic actor_critic_{nullptr};
    std::unique_ptr<PPOTrainer> trainer_;
    std::unique_ptr<RolloutBuffer> buffer_;

    size_t total_agents_{0};   // Every agent's row of the batched env buffers and actions.
    // Agents acting with the learning policy, rows [0, learner agents). Only they are trained on.
    size_t learner_agents_{0};
    size_t buffer_size_{0};
    int64_t total_steps_per_update_{0};
    size_t obs_size_{0};

    torch::Tensor actions_cpu_;
    torch::Tensor step_obs_gpu_;
    torch::Tensor step_masks_gpu_;
    torch::Tensor step_rewards_gpu_;
    torch::Tensor step_term_gpu_;
    torch::Tensor step_trunc_gpu_;
    torch::Tensor step_dones_gpu_;

    // Truncated agents' buffer indices and last obs, for one batched critic pass after the rollout.
    std::vector<int64_t> deferred_idx_;
    std::vector<float> deferred_obs_;

    // PFSP opponent slots: fixed modules whose weights are overwritten in place every update, so the inference
    // graphs that read them stay valid.
    std::vector<ActorCritic> opponent_slots_;
    // Each slot's inference runs on its own stream, so it overlaps with the learner's and the other slots'.
    std::vector<at::cuda::CUDAStream> opponent_streams_;

    // Past learner versions the opponent slots are loaded from. Null when PFSP is disabled.
    std::unique_ptr<OpponentPool> opponent_pool_;
    int64_t next_snapshot_step_{0};
    // Opponent obs and masks staged on the GPU, indexed by opponent row minus the learner agent count.
    torch::Tensor opp_obs_gpu_;
    torch::Tensor opp_masks_gpu_;

    // Evaluation gauntlets. Null when evaluation is off, and in render and benchmark runs.
    std::unique_ptr<Gauntlet> gauntlet_;
    int64_t next_eval_step_{0};

    // Runs a gauntlet on the current learner, then logs and prints its results.
    void run_evaluation();

    // One env group's slice of the rollout: its agent rows and its inference CUDA graph. The tensors are row views of
    // the runner's full-batch buffers, so every group writes disjoint rows. Graph outputs live in the graph's memory
    // pool and are rewritten by every replay.
    struct RolloutGroup {
        int64_t learner_begin = 0;
        int64_t learner_count = 0;

        // Row views.
        torch::Tensor obs_src;       // VecEnv's pinned obs rows that the graph uploads from.
        torch::Tensor masks_src;     // VecEnv's pinned action mask rows that the graph uploads from.
        torch::Tensor actions_cpu;
        torch::Tensor obs_gpu;
        torch::Tensor masks_gpu;
        torch::Tensor rewards_gpu;
        torch::Tensor term_gpu;
        torch::Tensor trunc_gpu;
        torch::Tensor dones_gpu;

        // The group's opponent rows for one opponent slot, as views like the learner rows above.
        struct OpponentRows {
            torch::Tensor obs_src;
            torch::Tensor masks_src;
            torch::Tensor obs_gpu;
            torch::Tensor masks_gpu;
            torch::Tensor actions_cpu;
        };
        std::vector<OpponentRows> opponents; // One per opponent slot.

        // Inference graph and its outputs.
        at::cuda::CUDAGraph graph;
        bool captured = false;
        torch::Tensor actions_gpu;
        torch::Tensor log_probs_gpu;
        torch::Tensor values_gpu;

        // Insert graph: uploads a step's results and writes the step into the buffer. The step it writes lives on the
        // device, and the graph advances it, so one capture serves every step. `buffer_step` is the host's count of
        // the same steps, checked against the device's at the end of each rollout.
        at::cuda::CUDAGraph insert_graph;
        bool insert_captured = false;
        torch::Tensor buffer_step_gpu;
        size_t buffer_step = 0;
        torch::Tensor rewards_src;   // VecEnv's pinned result rows that the insert graph uploads from.
        torch::Tensor term_src;
        torch::Tensor trunc_src;
    };
    std::vector<std::unique_ptr<RolloutGroup>> rollout_groups_;

    int64_t global_step_{0};

    // Periodic checkpoints. The last saved step lets the final save skip a checkpoint that was just written.
    int64_t next_checkpoint_step_{0};
    int64_t last_checkpoint_step_{-1};

    std::unique_ptr<util::EventFileWriter> logger_;
    bool log_write_failed_{false};

    // Benchmark runners measure one candidate config each, quietly and without logging.
    bool benchmark_child_ = false;
    // VecEnv's full batched obs buffer, which always holds every agent's latest obs. Set by `prepare_rollouts`.
    torch::Tensor batched_obs_;

    // Everything since the last TensorBoard log, written as one aggregated point per log. Rewards and metrics
    // keep accumulating inside the envs instead, until `update_telemetry_breakdowns` reads them at log time.
    struct LogWindow {
        int64_t steps = 0;
        int64_t updates = 0;
        double update_seconds = 0.0;
        double rollout_seconds = 0.0;
        double physics_wait_seconds = 0.0; // Part of the rollout the main thread spent waiting for the env workers.
        uint64_t goals = 0;
        uint64_t no_touch_truncations = 0;
        uint64_t time_limit_truncations = 0;
        uint64_t pfsp_wins = 0;
        uint64_t pfsp_games = 0;
        std::unordered_map<std::string, double> train_metrics; // Summed over updates.
    };
    LogWindow log_window_;
    int64_t next_log_step_{0};
    // The values of the TensorBoard write in progress (a log window or an evaluation), for the stop condition.
    TelemetryPoint telemetry_;
    std::optional<std::string> stop_reason_;

    // Logs a TensorBoard scalar at the current lifetime steps and records it in `telemetry_` as the float TensorBoard
    // got.
    void log_scalar(const std::string& tag, double value);

    // Hands the logged scalars to the OS, warning the first time a write fails.
    void flush_log();

    // Runs the stop condition on `telemetry_`, and on a reason to stop, keeps it, prints it and appends it to
    // `<bot name>.stops.txt` in `log_dir()`. Training stops before its next update.
    void check_stop_condition();

    // Writes the log window to TensorBoard as averages over its steps and updates, then clears it. Reads the envs'
    // accumulated reward and metric telemetry, so it must not run while an env group is stepping.
    void write_log_window();

    // Rollout bottleneck warnings, see `check_rollout_bottleneck`.
    size_t allowed_cpus_{0};                  // CPUs this process may run on, read before any thread is pinned.
    std::vector<double> recent_physics_wait_; // The last updates' Phys Wait fractions, oldest overwritten first.
    size_t next_physics_wait_{0};
    bool warned_physics_bound_{false};
    bool warned_main_bound_{false};

    // Every warning of this run, so fast scrolling updates can't hide them, see `warn`.
    struct RunWarning {
        std::string message;
        std::string reminder; // Short label repeated under every update.
        int update;           // The update it was raised in, 0 before training.
    };
    std::vector<RunWarning> warnings_;
    int current_update_{0};

    // Prints a warning and keeps it for the reminder line under every update and the end of run summary. `message`
    // is the full warning, printed now and again at the end of the run. `reminder` is a short label for the reminder
    // line; warnings sharing a label show it once.
    void warn(const std::string& message, const std::string& reminder);

    // Prints the reminder line of the warnings so far under an update. Prints nothing without warnings.
    void print_warning_reminders() const;

    // Prints every warning of the run again, at the end of training.
    void print_warning_summary() const;

    // Checks the reward entries against the match layouts. Throws on invalid entries and prints warnings for settings
    // that likely don't do what was intended.
    void validate_rewards();
    void validate_metrics();

    // Checks the CPU pinning config. Throws on CPUs this process can't run on and warns when the main thread's CPUs
    // are shared with the workers.
    void validate_cpu_pinning();

    // Warns, once per run, when the rollout's bottleneck has gone on for a while with CPUs that could help. Looks at
    // the median Phys Wait of the last updates, so it ignores the swings of a bot's play. Physics as the limit while
    // CPUs have no worker, or the main thread as the limit while it shares every CPU with the workers, both mean the
    // CPU setup leaves speed on the table. Configs the benchmark recommends trigger neither. `physics_wait` is the
    // share of this update's rollout the main thread spent waiting for the env workers.
    void check_rollout_bottleneck(double physics_wait);

    // Builds the envs, network, trainer, rollout buffer, PFSP opponent slots and gauntlet, and sizes the steps per
    // update and minibatches from them. Render gets one env.
    void setup_dimensions_and_buffers();

    // Creates the per-group row views of VecEnv's full batched `obs` and `masks` buffers for every env group.
    void setup_rollout_groups(const torch::Tensor& obs, const torch::Tensor& masks);

    // Overwrites an opponent slot's weights in place, keeping the addresses its inference graphs read. Must not run
    // while a rollout inference graph replay is in flight. `params` are the weights in `parameters()` order of an
    // ActorCritic with the same config; undefined tensors are skipped, leaving the slot's weight as is.
    void load_opponent_slot(size_t slot, const std::vector<torch::Tensor>& params);

    // The rollout inference work captured in a group's CUDA graph. Uploads the group's obs and masks, samples actions,
    // and queues the actions' copy into its `actions_cpu` rows. Does the same for each opponent slot's rows of the
    // group, sampling from that slot's policy on the slot's stream. Inside a capture, each slot becomes a parallel
    // branch of the graph. Returns the sampled actions, their log probs, and the state values.
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> inference_graph_logic(RolloutGroup& group);

    // Samples actions for a group's current obs by replaying its inference graph, capturing it on first use. Blocks
    // until the actions are in the group's `actions_cpu` rows. The group's graph outputs hold the results until its
    // next call. `obs` and `masks` are the group's rows of VecEnv's buffers and must be the same rows on every call.
    void infer_group(RolloutGroup& group, const torch::Tensor& obs, const torch::Tensor& masks);

    // The insert work captured in a group's insert graph. Uploads the group's rewards and episode ends, writes the
    // step's obs, masks, inference outputs and results into the buffer at the group's device step, and advances that
    // step.
    void insert_graph_logic(RolloutGroup& group);

    // Stores a group's truncated agents for bootstrapping, and inserts the step into the buffer by replaying the
    // group's insert graph, capturing it on first use. Doesn't wait for the GPU. Must run before the group's next
    // `infer_group`, which overwrites the obs rows and graph outputs it inserts. `step` must be the group's next
    // buffer step, which the insert graph writes, and `step_res` the group's rows of the step result, the same rows
    // on every call.
    void finish_group_step(RolloutGroup& group, size_t step, const env::BatchedStepResult& step_res);

    // Resets the envs and sets up the rollout groups on VecEnv's batched buffers. Run once before rollouts.
    void prepare_rollouts();

    // Collects one update's rollout into the buffer, including the deferred truncation bootstraps. Needs
    // `prepare_rollouts` and the opponent slots loaded first. Returns the seconds the main thread spent waiting for
    // the env workers.
    double collect_rollout();

    // Bootstraps the rollout's cutoff from the critic and computes the buffer's returns and advantages.
    void compute_advantages();

    // Loads the bot's latest checkpoint in `dir` and returns its steps, or 0 without one. Throws when the model doesn't
    // fit this config. An optimizer state that doesn't load gives a fresh optimizer.
    int64_t load_latest_checkpoint(const std::string& dir);

    // Writes `model.pt` (with its `ModelConfig`) and `optimizer.pt` into `<dir>/<bot name>_<lifetime steps>/`.
    void save_checkpoint(const std::string& dir) const;

    // Where the event file and the stops file go: `logs/`, or `logs/<run_name>/`.
    [[nodiscard]] std::string log_dir() const;

    // The config saved with every model: the network config and the obs settings from the runner config.
    [[nodiscard]] ModelConfig model_config() const;

    // The training loop, up to `num_updates` updates. `stop_flag` stops it after the current update. Checkpoints go
    // to `checkpoint_dir`.
    void run_training(int num_updates, const std::atomic<bool>& stop_flag, const std::string& checkpoint_dir);

    // A benchmark runner for one candidate config. Prints nothing while building and never logs.
    PPORunner(const RunnerConfig& config, bool benchmark_child);

    // Measures thread counts, CPU pinning and env counts, then prints the results and the recommended config.
    // `stop_flag` stops it early, printing what was measured so far.
    void run_benchmark(const std::atomic<bool>& stop_flag);

    // Calibrates the Nexto ladder (see `RunnerConfig::calibrate_nexto_ladder`): the shipped file for the default
    // settings, else `<checkpoint_dir>/nexto_ladder.txt`, unless `eval_cfg.nexto_ladder_path` was changed.
    void run_ladder_calibration(const std::string& checkpoint_dir);

    // Timing of one benchmark sample.
    struct UpdateSample {
        std::vector<double> update_seconds;  // One per measured update: rollout, advantages and training.
        std::vector<double> rollout_seconds;
        std::vector<double> physics_wait;    // Fraction of each update's rollout spent waiting for the env workers.
    };

    // Times training updates of this benchmark runner under one workload, the same way `run_training` runs them. The
    // rollouts and the training between them both count: back-to-back rollouts alone run at a different speed than in
    // training on some CPU setups. `heavy` picks the heavy workload (see `RunnerConfig::benchmark`). `warmup` updates
    // run first and aren't measured, then `measured` updates are.
    UpdateSample measure_updates(bool heavy, int warmup, int measured);

    // Plays one env in the RocketSim visualizer until `stop_flag` is set.
    void run_render(const std::atomic<bool>& stop_flag);

public:
    explicit PPORunner(const RunnerConfig& config);
    ~PPORunner();

    /**
     * @brief Runs what the config asks for: benchmark mode, ladder calibration, render, or training. Render and
     * training resume from the bot's latest checkpoint in `checkpoint_dir`, and training saves there.
     *
     * Training runs up to `num_updates` updates, stopping early at `train_until_steps` or when `stop_flag` is set, and
     * saves a checkpoint at the end. With 0 updates it re-saves the latest checkpoint in place, which gives an older
     * checkpoint its stored config.
     */
    void run(int num_updates, const std::atomic<bool>& stop_flag, const std::string& checkpoint_dir);

    /**
     * @brief Why the stop condition stopped training, if it did.
     */
    [[nodiscard]] const std::optional<std::string>& stop_reason() const { return stop_reason_; }
};

} // namespace buta_ppo::rl
