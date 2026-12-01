// buta-ppo/src/rl/ppo_trainer.hpp
#pragma once

#include "actor_critic.hpp"
#include "optimizers.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <torch/torch.h>
#include <ATen/cuda/CUDAGraph.h>

namespace buta_ppo::rl {

class RolloutBuffer;

/**
 * @brief PPO's hyperparameters and optimizer.
 */
struct PPOConfig {
    float clip_ratio = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.035f;
    float max_grad_norm = 0.5f;

    int epochs = 3;
    int64_t mini_batch_size = 1024; // Set by the runner from `RunnerConfig::num_minibatches`, overwriting this.

    float gae_gamma = 0.99f;
    float gae_lambda = 0.95f;

    // Optimizer per network section and parameter role. See `OptimizerConfig` presets.
    OptimizerConfig optimizer = OptimizerConfig::adam(3e-4f);
    // Scales every learning rate above by lifetime steps, e.g. for a decay. The default keeps them as set.
    LrSchedule lr_schedule;
};

// Runs PPO updates on the network from a filled `RolloutBuffer`. A minibatch's forward, loss, backward, clip and
// optimizer step are captured as one CUDA graph and replayed for every minibatch.
class PPOTrainer {
private:
    PPOConfig config_;
    ActorCritic actor_critic_;
    torch::Device device_;

    std::vector<torch::Tensor> params_;

    // One graph-safe optimizer per distinct spec. Together they cover every parameter exactly once.
    std::vector<std::unique_ptr<GraphSafeOptimizer>> optimizers_;
    // Every learning rate is multiplied by it inside the training graph. See `set_lr_scale`.
    torch::Tensor lr_scale_;
    float lr_scale_value_ = 1.0f;

    // Reused grad handle list for clipping. Grads are re-created by each backward (set_to_none).
    std::vector<torch::Tensor> grads_;

    // A permutation of the buffer's rows, redrawn every epoch.
    torch::Tensor batch_indices_;

    at::cuda::CUDAGraph graph_;
    bool graph_captured_ = false;

    // The graph reads its minibatch from these, refilled by a gather before each replay.
    torch::Tensor static_mb_obs_;
    torch::Tensor static_mb_actions_;
    torch::Tensor static_mb_action_masks_;
    torch::Tensor static_mb_old_log_probs_;
    torch::Tensor static_mb_advantages_;
    torch::Tensor static_mb_returns_;

    // And writes its metrics here, read after each replay.
    torch::Tensor static_policy_loss_;
    torch::Tensor static_approx_kl_;
    torch::Tensor static_clip_fraction_;
    torch::Tensor static_value_loss_;
    torch::Tensor static_entropy_;
    torch::Tensor static_normalized_entropy_;

    // Every optimizer's state tensors, keyed `<state>.<parameter name>`.
    [[nodiscard]] std::vector<std::pair<std::string, torch::Tensor>> optimizer_state() const;

    // One minibatch from the static inputs to the optimizer step. Captured once, then replayed.
    void execute_minibatch_graph_logic();

public:
    // `verbose` prints the network's parameter counts.
    PPOTrainer(PPOConfig config, ActorCritic actor_critic, torch::Device device, bool verbose = true);

    // One PPO update, `epochs` passes over the buffer in shuffled minibatches. Returns the losses, entropy, normalized
    // entropy, approx KL and clip fraction averaged over minibatches, the explained variance and the lr scale.
    [[nodiscard]] std::unordered_map<std::string, float> train_step(const RolloutBuffer& buffer);

    // Every learning rate is multiplied by `scale` from the next `train_step` on. 1 at the start.
    void set_lr_scale(float scale);

    // Every optimizer's state, keyed by state and parameter name.
    void save_optimizer(const std::string& path) const;

    // Loads `save_optimizer`'s file into the existing state tensors. Returns false and leaves the state untouched if
    // the file can't be read or doesn't match the network and optimizers.
    bool load_optimizer(const std::string& path);
};

} // namespace buta_ppo::rl
