// buta-ppo/src/rl/rollout_buffer.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <torch/torch.h>

namespace buta_ppo::rl {

// One update's experience, `[step, agent]`, learner agents only. The insert graph writes the tensors at fixed
// addresses, so they're never reallocated.
class RolloutBuffer {
private:
    size_t buffer_size_;
    size_t num_agents_;

    // Pinned copies for GAE on the CPU.
    torch::Tensor cpu_rewards_;
    torch::Tensor cpu_values_;
    torch::Tensor cpu_dones_;
    torch::Tensor cpu_advantages_;
    torch::Tensor cpu_last_val_;
    std::vector<float> last_gae_;

public:
    torch::Tensor obs;
    torch::Tensor actions;
    torch::Tensor action_masks;
    torch::Tensor rewards;
    torch::Tensor dones;
    torch::Tensor log_probs;
    torch::Tensor values;

    torch::Tensor advantages;
    torch::Tensor returns;

    RolloutBuffer(size_t buffer_size, size_t num_agents, size_t obs_size, size_t action_space_size,
                  torch::Device device);

    // Writes one step for agents `[agent_offset, agent_offset + rows)`. `step` is a one-element int64 tensor on the
    // buffer's device, so a captured graph can advance it and replay the same insert every step.
    void insert(
        const torch::Tensor& step,
        int64_t agent_offset,
        const torch::Tensor& step_obs,
        const torch::Tensor& step_actions,
        const torch::Tensor& step_action_masks,
        const torch::Tensor& step_rewards,
        const torch::Tensor& step_dones,
        const torch::Tensor& step_log_probs,
        const torch::Tensor& step_values
    );

    // GAE and returns, on the CPU. `last_values` are the critic's values for the obs after the last step. Truncated
    // steps must already have their bootstrap in the reward, since `dones` stops it for terminal and truncated alike.
    void compute_returns_and_advantages(const torch::Tensor& last_values, float gamma, float gae_lambda);
};

} // namespace buta_ppo::rl
