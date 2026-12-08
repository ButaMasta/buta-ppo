// buta-ppo/src/rl/actor_critic.hpp
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <torch/torch.h>

namespace buta_ppo::rl {

/**
 * @brief The network's hidden layer sizes. The shared MLP feeds both the actor's and the critic's MLP, and any of the
 * three can be empty. The runner fills in `obs_size` and `action_size` from the obs builder and action parser.
 */
struct ActorCriticConfig {
    int64_t obs_size = 0;
    int64_t action_size = 0;

    std::vector<int64_t> shared_layers;
    std::vector<int64_t> actor_layers;
    std::vector<int64_t> critic_layers;

    // A LayerNorm between each hidden layer and its ReLU.
    bool use_layer_norm = true;

    bool operator==(const ActorCriticConfig&) const = default;
};

// What a model file stores besides its weights, so it can rebuild its network and obs builder without the training
// config, e.g. in the RLBot bot.
struct ModelConfig {
    ActorCriticConfig network;
    int64_t max_players_per_team;
    int64_t ticks_per_step;

    bool operator==(const ModelConfig&) const = default;
};

// The network section a parameter belongs to.
enum class ParamSection { Shared, Actor, Critic };

// A parameter's role, which picks its optimizer.
enum class ParamKind {
    HiddenWeight, // Hidden-to-hidden Linear weight.
    IOWeight,     // Input-layer or output-head Linear weight.
    Vector        // Bias or LayerNorm parameter.
};

struct ParamInfo {
    std::string name;
    torch::Tensor tensor;
    ParamSection section;
    ParamKind kind;
};

// The policy and value network. A shared MLP feeds the actor's and critic's own MLPs, each ending in a Linear head.
class ActorCriticImpl : public torch::nn::Module {
private:
    torch::nn::Sequential shared_mlp_{nullptr};
    torch::nn::Sequential actor_mlp_{nullptr};
    torch::nn::Sequential critic_mlp_{nullptr};
    torch::nn::Linear actor_head_{nullptr};
    torch::nn::Linear critic_head_{nullptr};

    // Names of the Linear weights fed directly by the raw obs.
    std::vector<std::string> input_weight_names_;

public:
    explicit ActorCriticImpl(const ActorCriticConfig& config);

    // Every parameter with its section and kind, in `named_parameters()` order.
    [[nodiscard]] std::vector<ParamInfo> parameter_layout() const;

    // Copies a model file's weights into the network's existing tensors, which keep their devices and addresses.
    // Unlike `torch::load`, it throws, naming the first mismatch, unless the file has exactly this network's tensors
    // and shapes, so a checkpoint from another config fails instead of loading silently. A stored `ModelConfig` is
    // skipped, so files without one load too.
    void load_weights(const std::string& path);

    // Unmasked logits and values. `forward_actor` and `forward_critic` skip the other branch.
    [[nodiscard]] std::tuple<torch::Tensor, torch::Tensor> forward(torch::Tensor obs);
    [[nodiscard]] torch::Tensor forward_actor(torch::Tensor obs);
    [[nodiscard]] torch::Tensor forward_critic(torch::Tensor obs);

    // Masks may be float (rollout, evaluation) or bool (training), nonzero where the action is valid.

    // Sampled actions, their log probs and the values, for the rollout. No grad.
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> get_action_and_value(
        torch::Tensor obs,
        torch::Tensor action_masks
    );

    // Sampled actions without the critic, for PFSP opponents.
    torch::Tensor sample_action(torch::Tensor obs, torch::Tensor action_masks);

    // The most likely valid actions, without the critic. How the bot plays outside training.
    torch::Tensor best_action(torch::Tensor obs, torch::Tensor action_masks);

    // `actions`' log probs under the current policy, the policy's entropy and the values, with grad, for the PPO loss.
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> evaluate_actions(
        torch::Tensor obs,
        torch::Tensor actions,
        torch::Tensor action_masks
    );
};

TORCH_MODULE(ActorCritic);

// Saves `model`'s weights with `config`, the config it was built and trained with.
void save_model(const ActorCritic& model, const ModelConfig& config, const std::string& path);

// The `ModelConfig` stored in a model file, without loading the weights. nullopt for a file saved without one. Throws
// if the file can't be read or its config is incomplete or from a newer format.
[[nodiscard]] std::optional<ModelConfig> read_model_config(const std::string& path);

// One line, for logs and error messages.
[[nodiscard]] std::string describe_model_config(const ModelConfig& config);

// The network's shape as `<name> <values>` lines, for the meta.txt of a directory whose model files must match it.
[[nodiscard]] std::string network_shape_text(const ActorCriticConfig& config);

} // namespace buta_ppo::rl