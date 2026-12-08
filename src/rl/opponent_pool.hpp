// buta-ppo/src/rl/opponent_pool.hpp
#pragma once

#include "actor_critic.hpp"
#include "pfsp.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <vector>

namespace buta_ppo::rl {

/**
 * @brief The pool of past learner versions that PFSP samples opponents from, with the learner's win rate against each.
 *
 * Once opened on a directory, the pool is saved there. Each snapshot is a full model file `<steps>.pt`, loadable like
 * any checkpoint's `model.pt`, next to the win records in `state.txt` and the network shape in `meta.txt`. Without a
 * directory it lives only in memory.
 */
class OpponentPool {
public:
    struct Snapshot {
        // The learner's lifetime steps when the snapshot was taken, which identify the version.
        int64_t steps = 0;
        // Pinned CPU copies of the weights in `parameters()` order. The critic's are left undefined, since opponents
        // never run it.
        std::vector<torch::Tensor> params;
        // The learner's decayed results against this snapshot.
        double wins = 0.0;
        double games = 0.0;

        // The learner's estimated win rate against this snapshot, 0.5 before any games.
        [[nodiscard]] double win_rate() const { return (wins + 1.0) / (games + 2.0); }
    };

    // `model_config` needs its obs and action sizes filled in. It's saved with each snapshot.
    OpponentPool(const PFSPConfig& config, const ModelConfig& model_config, uint32_t seed = std::random_device{}());

    // Loads the pool saved in `dir` (created if missing) and keeps saving it there. Snapshots newer than `max_steps`
    // belong to a rolled-back run and are deleted. A pool saved with a different network shape can't be played, so
    // it's moved to `<dir>.stale-<unix time>` and a fresh pool is started.
    void open(const std::filesystem::path& dir, int64_t max_steps);

    // Writes the win records to the pool's directory, if it has one.
    void save_state() const;

    // Adds a snapshot of `learner`'s current weights and saves it, evicting one if the pool is over its size.
    // Invalidates the indices from `sample`.
    void add(int64_t steps, const ActorCritic& learner);

    // Samples `count` snapshots by their PFSP weights, distinct while the pool has enough. Returns indices into the
    // pool, valid until the next `add`.
    [[nodiscard]] std::vector<size_t> sample(size_t count);

    // Records the learner's results against the snapshot at `idx`. Each game decays its earlier results.
    void record(size_t idx, uint32_t wins, uint32_t losses);

    [[nodiscard]] const Snapshot& operator[](size_t idx) const { return snapshots_.at(idx); }
    [[nodiscard]] size_t size() const { return snapshots_.size(); }
    [[nodiscard]] bool empty() const { return snapshots_.empty(); }

private:
    // Snapshots with fewer decayed games than this aren't trusted enough to be evicted for being beaten.
    static constexpr double EVICT_MIN_GAMES = 20.0;

    PFSPConfig config_;
    ModelConfig model_config_;
    std::vector<Snapshot> snapshots_; // Oldest first.
    std::mt19937 rng_;
    std::filesystem::path dir_; // Empty for an in-memory pool.

    // Copies `net`'s non-critic weights into a new snapshot.
    [[nodiscard]] static Snapshot make_snapshot(int64_t steps, const ActorCritic& net);
    // A snapshot's PFSP sampling weight, in [min_weight, 1].
    [[nodiscard]] double weight(const Snapshot& snapshot) const;
    // Removes the snapshot the learner beats most among those with enough games, or else the oldest, and deletes its
    // file. The newest snapshot is never removed.
    void evict();
};

} // namespace buta_ppo::rl
