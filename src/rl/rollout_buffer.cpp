// buta-ppo/src/rl/rollout_buffer.cpp
#include "rollout_buffer.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace buta_ppo::rl {

RolloutBuffer::RolloutBuffer(size_t buffer_size, size_t num_agents, size_t obs_size, size_t action_space_size,
                             torch::Device device)
    : buffer_size_(buffer_size), num_agents_(num_agents) {
    const auto float32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    const auto int64_opts = torch::TensorOptions().device(device).dtype(torch::kInt64);
    const auto bool_opts = torch::TensorOptions().device(device).dtype(torch::kBool);

    const int64_t b_size = static_cast<int64_t>(buffer_size_);
    const int64_t n_agents = static_cast<int64_t>(num_agents_);
    const int64_t o_size = static_cast<int64_t>(obs_size);
    const int64_t a_size = static_cast<int64_t>(action_space_size);

    obs          = torch::zeros({b_size, n_agents, o_size}, float32_opts);
    actions      = torch::zeros({b_size, n_agents}, int64_opts);
    action_masks = torch::zeros({b_size, n_agents, a_size}, bool_opts);
    rewards      = torch::zeros({b_size, n_agents}, float32_opts);
    dones        = torch::zeros({b_size, n_agents}, float32_opts);
    log_probs    = torch::zeros({b_size, n_agents}, float32_opts);
    values       = torch::zeros({b_size, n_agents}, float32_opts);
    advantages   = torch::zeros({b_size, n_agents}, float32_opts);
    returns      = torch::zeros({b_size, n_agents}, float32_opts);

    const auto pinned_opts = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32).pinned_memory(true);
    cpu_rewards_    = torch::zeros({b_size, n_agents}, pinned_opts);
    cpu_values_     = torch::zeros({b_size, n_agents}, pinned_opts);
    cpu_dones_      = torch::zeros({b_size, n_agents}, pinned_opts);
    cpu_advantages_ = torch::zeros({b_size, n_agents}, pinned_opts);
    cpu_last_val_   = torch::zeros({n_agents}, pinned_opts);

    last_gae_.resize(num_agents_, 0.0f);
}

void RolloutBuffer::insert(
    const torch::Tensor& step,
    int64_t agent_offset,
    const torch::Tensor& step_obs,
    const torch::Tensor& step_actions,
    const torch::Tensor& step_action_masks,
    const torch::Tensor& step_rewards,
    const torch::Tensor& step_dones,
    const torch::Tensor& step_log_probs,
    const torch::Tensor& step_values
) {
    TORCH_CHECK(step.numel() == 1 && step.scalar_type() == torch::kInt64 && step.device() == obs.device(),
                "RolloutBuffer insert needs the step as a one-element int64 tensor on the buffer's device.");
    const int64_t count = step_obs.size(0);
    if (agent_offset < 0 || agent_offset + count > static_cast<int64_t>(num_agents_)) {
        throw std::out_of_range("RolloutBuffer insert is outside the buffer.");
    }

    // The step is only known on the device, so a step past the end fails the copy's index check instead of here.
    // `to` casts float masks to bool and is a no-op when the type already matches.
    const auto write = [&](torch::Tensor& dst, const torch::Tensor& src) {
        dst.narrow(1, agent_offset, count).index_copy_(0, step, src.to(dst.scalar_type()).unsqueeze(0));
    };
    write(obs, step_obs);
    write(actions, step_actions);
    write(action_masks, step_action_masks);
    write(rewards, step_rewards);
    write(dones, step_dones);
    write(log_probs, step_log_probs);
    write(values, step_values);
}

void RolloutBuffer::compute_returns_and_advantages(const torch::Tensor& last_values, float gamma, float gae_lambda) {
    cpu_rewards_.copy_(rewards, true);
    cpu_values_.copy_(values, true);
    cpu_dones_.copy_(dones, true);
    cpu_last_val_.copy_(last_values, true);

    // Ensure all copies are done before accessing pointers.
    torch::cuda::synchronize();

    const float* r_ptr = cpu_rewards_.data_ptr<float>();
    const float* v_ptr = cpu_values_.data_ptr<float>();
    const float* d_ptr = cpu_dones_.data_ptr<float>();
    float* adv_ptr = cpu_advantages_.data_ptr<float>();
    const float* lv_ptr = cpu_last_val_.data_ptr<float>();

    const int64_t n_steps = buffer_size_;
    const int64_t n_agents = num_agents_;

    std::fill(last_gae_.begin(), last_gae_.end(), 0.0f);

    for (int64_t step = n_steps - 1; step >= 0; --step) {
        for (int64_t agent = 0; agent < n_agents; ++agent) {
            const int64_t idx = step * n_agents + agent;

            const float next_val = (step == n_steps - 1) ? lv_ptr[agent] : v_ptr[idx + n_agents];
            // dones[step] marks whether the action at `step` ended the episode, so it masks this step's own bootstrap.
            const float next_non_term = 1.0f - d_ptr[idx];

            const float delta = r_ptr[idx] + gamma * next_val * next_non_term - v_ptr[idx];
            last_gae_[agent] = delta + gamma * gae_lambda * next_non_term * last_gae_[agent];
            adv_ptr[idx] = last_gae_[agent];
        }
    }

    advantages.copy_(cpu_advantages_, true);
    torch::add_out(returns, advantages, values);
}

} // namespace buta_ppo::rl
