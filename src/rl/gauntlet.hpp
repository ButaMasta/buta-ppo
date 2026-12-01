// buta-ppo/src/rl/gauntlet.hpp
#pragma once

#include "actor_critic.hpp"
#include "eval_ledger.hpp"
#include "nexto_ladder.hpp"
#include "rating.hpp"
#include "env/eval_vec_env.hpp"
#include "external/nexto/nexto_bot.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace buta_ppo::rl {

/**
 * @brief Config for evaluation gauntlets: periodic matches of the learner against fixed anchors, rated with
 * Bradley–Terry, to track its skill over training.
 *
 * Every `steps_per_eval` lifetime steps, training pauses and the learner plays every active anchor from a fixed bank
 * of jittered kickoffs, each start state once from each side, with both sides playing their most likely action.
 * Results go to `<checkpoint dir>/<bot name>_eval/`.
 *
 * With `nexto` (the default), ratings are on a fixed scale: Nexto, the RLBot botpack bot, playing its best action is
 * 1500 Elo in every team size it plays (1v1 to 3v3). Each evaluation the learner also plays, per team size, the rung
 * of a ladder of weaker Nexto (more random play, see `NextoLadder`) closest to its level, found by a short search the
 * first time. Team sizes above 3 keep the first anchor as their reference, at 0.
 */
struct EvalConfig {
    // Lifetime steps between evaluations. 0 turns evaluation off.
    int64_t steps_per_eval = 50'000'000;

    // Team sizes rated, each played as NvN with its own rating. Empty uses every even layout in the match distributions.
    std::vector<size_t> team_sizes = {};

    // Start states per team size. Each is played from both sides against every active anchor.
    size_t bank_size = 64;
    uint32_t bank_seed = 12345;
    float pos_jitter = 2.5f;  // Kickoff car position jitter, in uu.
    float yaw_jitter = 0.01f; // Kickoff car yaw jitter, in radians.

    // A game with no goal by then is a draw.
    float game_cap_seconds = 150.0f;

    // Most anchors the learner plays at once. When more qualify, the newest are played.
    size_t active_anchors = 4;
    // The learner becomes an anchor once its score (draws count half) against the newest anchor, over all team sizes,
    // reaches this.
    float promote_win_rate = 0.7f;
    // An anchor is skipped while the learner's predicted score against it (from their ratings, averaged over the team
    // sizes) is above this, since those games say little about the learner. It comes back if the learner falls back.
    // The newest anchor is always played, and 1 plays every anchor up to `active_anchors`.
    float retire_win_rate = 0.85f;

    // Draws added against every anchor when fitting a rating, which keeps it finite after a perfect record.
    int virtual_draws = 1;

    // Nexto as the fixed reference (see above). A run's first evaluation places the learner on the ladder, which takes
    // a few rounds of Nexto games.
    bool nexto = true;
    std::string nexto_model_path = "src/external/nexto/nexto-model.pt";
    // The ladder's ratings, calibrated for the default kickoff jitter and game cap. With other values the ladder is
    // calibrated once at startup (about 90 s) and saved as `<checkpoint dir>/nexto_ladder.txt`.
    std::string nexto_ladder_path = "src/external/nexto/nexto_ladder.txt";
    // Kickoffs per team size and pairing of rungs, and how many rungs above each rung a
    // `RunnerConfig::calibrate_nexto_ladder` run plays. They set its precision and run time (about 15 minutes with
    // these), not which ladder evaluation uses, so they change nothing until a calibration runs.
    size_t nexto_calibration_bank_size = 512;
    size_t nexto_calibration_rungs_above = 2;

    [[nodiscard]] bool enabled() const { return steps_per_eval > 0; }
};

// The learner's results in one team size from one evaluation.
struct EvalSizeResult {
    size_t team_size = 0;
    double elo = 0.0;
    double elo_std_error = 0.0;
    // Against the snapshot anchors only, so they mean the same with Nexto on or off. All 0 on a run's first evaluation
    // with Nexto, which plays only Nexto.
    int wins = 0;
    int losses = 0;
    int draws = 0;
    double mean_game_seconds = 0.0;
    // The last Nexto rung played in this team size (where a placement search ended), and the learner's score against it.
    std::optional<float> nexto_beta{};
    double nexto_score = 0.0;
    // The learner's Nexto-only rating minus its snapshot-only rating, in Elo, which shows whether the fixed reference
    // agrees with the snapshot chain. Set only when both were played and some rung's score was within 0.05 to 0.95,
    // since past the ladder's ends the Nexto-only rating can't follow the learner.
    std::optional<double> nexto_gap_elo{};
    double nexto_gap_std_error = 0.0;
};

// The learner's results against one Nexto rung in one team size.
struct EvalNextoResult {
    size_t team_size = 0;
    float beta = 1.0f;
    int wins = 0;
    int losses = 0;
    int draws = 0;
};

// The results of one `Gauntlet::run`, for logging.
struct EvalResult {
    bool played = false;   // False when there was nothing to play yet, so the learner only became the first anchor.
    bool promoted = false; // Whether the learner became an anchor.
    std::vector<int64_t> anchors_played; // Lifetime steps of the anchors played, oldest first.
    std::vector<EvalNextoResult> nexto_played; // In the order played.
    std::vector<EvalSizeResult> sizes;
    double seconds = 0.0;
};

/**
 * @brief Runs evaluation gauntlets and keeps their anchors and results.
 *
 * Anchors are past learners, saved as `snapshot_<steps>.pt` model files next to the ledger. Every anchor's ratings
 * are the learner's fitted ratings at the evaluation that promoted it, and never change. Without Nexto, the first
 * anchor is the reference, rated 0 in every team size. With Nexto, the learner's ratings in 1v1 to 3v3 are fitted
 * against the Nexto rungs it played too, at their ladder ratings.
 *
 * Games are played in two phases: the snapshot anchors' games, then the Nexto games, which play in lockstep.
 */
class Gauntlet {
public:
    // `config.team_sizes` must already be resolved. The env workers share `worker_cpus` (empty leaves them unpinned),
    // and the anchors run on `device` like the learner.
    Gauntlet(const EvalConfig& config, const ModelConfig& model_config, size_t num_threads,
             const std::vector<int>& worker_cpus, torch::Device device);

    // Loads the anchors and ledger in `dir`, or starts fresh there. Anything newer than `max_steps` belongs to a
    // rolled-back run and is deleted.
    void open(const std::filesystem::path& dir, int64_t max_steps);

    // Plays the learner against the active anchors, rates it, and promotes it if it passed the newest anchor. With no
    // anchors yet, the learner only becomes the first one.
    EvalResult run(int64_t learner_steps, ActorCritic learner);

    // Whether there's no anchor yet, so the next `run` makes the learner the first one.
    [[nodiscard]] bool empty() const { return anchors_.empty(); }

private:
    EvalConfig config_;
    ModelConfig model_config_;
    torch::Device device_;

    // Games are laid out slot by slot, then team size, then bank state, then side (learner blue first). Only the slots
    // holding an active anchor are played, which are the first ones, so their games are a prefix.
    std::unique_ptr<env::EvalVecEnv> env_;
    // One network per active anchor.
    std::vector<ActorCritic> slots_;
    // The anchor whose weights each slot holds, or -1 for none, so unchanged slots aren't reloaded.
    std::vector<int64_t> slot_anchors_;
    // Every anchor's lifetime steps, oldest first.
    std::vector<int64_t> anchors_;
    // The anchors the next games are played against, oldest first, so slot i holds active_[i] and the newest anchor
    // is in the last one. Chosen by `select_active`.
    std::vector<int64_t> active_;

    EvalLedger ledger_;
    std::filesystem::path dir_;

    // Every Nexto rung (strongest first, all sharing one network), the ladder's ratings, and the team sizes Nexto
    // plays. Nexto's games follow the snapshot games from `nexto_begin_`, by team size (of `nexto_sizes_`), bank state,
    // then side.
    std::vector<std::shared_ptr<external::NextoBot>> rungs_;
    NextoLadder ladder_;
    std::vector<size_t> nexto_sizes_;
    size_t nexto_begin_ = 0;
    // Kept for calibrating the ladder in `open`.
    size_t num_threads_ = 1;
    std::vector<int> worker_cpus_;

    // Compact inference buffers, sized for every row of the evaluation envs. Each step the running games' rows are
    // gathered to the front, the learner's first, then each slot's. The CPU ones are pinned for async copies.
    std::vector<size_t> row_index_; // The batched row each compact row comes from.
    torch::Tensor obs_staging_;
    torch::Tensor masks_staging_;
    torch::Tensor obs_gpu_;
    torch::Tensor masks_gpu_;
    torch::Tensor actions_gpu_;
    torch::Tensor actions_cpu_;
    // Every batched row's action for `EvalVecEnv::step`, scattered from the compact ones.
    std::vector<int> step_actions_;

    // An anchor's name in the ledger, e.g. "snapshot_465862848", and its model file next to the ledger.
    [[nodiscard]] static std::string anchor_id(int64_t steps);
    [[nodiscard]] std::filesystem::path anchor_path(int64_t steps) const;
    // The settings that make ratings comparable, saved as meta.txt. A change starts a fresh ledger.
    [[nodiscard]] std::string meta_text() const;
    // The learner's latest rating in `team_size`, or null before its first. Rows are in time order, so it's the last.
    [[nodiscard]] const EvalLedger::Rating* latest_rating(size_t team_size) const;
    // The learner's predicted score against an anchor, σ(learner's latest rating − anchor's rating), averaged over the
    // team sizes where both are rated. None when no size has both.
    [[nodiscard]] std::optional<double> predicted_score(int64_t anchor) const;
    // Picks the anchors to play and loads them into the slots. The newest is always played, then older ones, newest
    // first, whose predicted score is at most `retire_win_rate` or unknown, up to `active_anchors`.
    void select_active();
    // Saves the learner as an anchor.
    void promote(int64_t steps, const ActorCritic& learner);
    // Plays games [begin, end) until all have ended, the learner on its rows and slot s's anchor on the rows of slot
    // s's games. Only the running games' rows go through the networks.
    void play_games(size_t begin, size_t end, size_t real_slots, ActorCritic& learner);
    // Plays the Nexto games. Each team size plays the rung nearest the learner's rating, or binary-searches the ladder
    // when it has none yet. Each rung's results go to the ledger and to `rated` (per team size, for the fit).
    void play_nexto(int64_t learner_steps, ActorCritic& learner, std::vector<std::vector<AnchorResult>>& rated,
                    EvalResult& result);
};

} // namespace buta_ppo::rl
