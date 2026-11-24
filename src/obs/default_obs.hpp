// buta-ppo/src/obs/default_obs.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "util/game_constants.hpp"

#include <vector>
#include <cstdint>
#include <cstddef>
#include <random>
#include <array>
#include <utility>

// Forward declaration.
namespace buta_ppo::env { struct AgentMeta; }

namespace buta_ppo::obs {

class DefaultObs {
public:
    static constexpr size_t AGENT_CAR_OBS = 25;
    static constexpr size_t OTHER_CAR_OBS = 31;
    static constexpr size_t BALL_OBS = 15;

    static constexpr size_t BALL_PRED_TIMES_COUNT = 6;
    static constexpr float BALL_PRED_TIMES[BALL_PRED_TIMES_COUNT] = {
        0.01f,  // Next action since these are rounded to tick_skip_ intervals.
        0.50f,  // ~0.5 seconds.
        1.00f, // 1.00 seconds.
        2.00f, // 2.00 seconds.
        3.00f, // 3.00 seconds.
        4.00f  // 4.00 seconds.
    };

    static constexpr float POS_MOE = 1.0f;
    static constexpr float VEL_MOE = 3.5f;
    static constexpr float ANG_VEL_MOE = 1.5f;

    static constexpr size_t BOOST_PAD_OBS = 34;

    static constexpr size_t BOOST_PADS_BIG_COUNT = 6;
    static constexpr size_t BOOST_PADS_SMALL_COUNT = 28;

    // This is unfortunately the easiest way to do X-axis boost pad mirroring efficiently.
    static constexpr size_t BIG_PAD_INVERT_X[BOOST_PADS_BIG_COUNT] = {1, 0, 3, 2, 5, 4};
    static constexpr size_t SMALL_PAD_INVERT_X[BOOST_PADS_SMALL_COUNT] = {
        0, 2, 1, 4, 3, 5, 7, 6, 9, 8, 11, 10, 12, 14, 13, 15, 
        17, 16, 19, 18, 21, 20, 22, 24, 23, 26, 25, 27
    };

    static constexpr float POS_COEF_X = 1.0f / util::game::SIDE_WALL_X;
    static constexpr float POS_COEF_Y = 1.0f / util::game::BACK_NET_Y;
    static constexpr float POS_COEF_Z = 1.0f / util::game::CEILING_Z;
    static constexpr float VEL_COEF = 1.0f / util::game::BALL_MAX_SPEED;
    static constexpr float ANG_VEL_COEF = 1.0f / 6.0f;
    static constexpr float BOOST_COEF = 1.0f / 100.0f;
    static constexpr float DEMO_COEF = 1.0f / 3.0f;
    static constexpr float COOLDOWN_BIG_COEF = 1.0f / 10.0f;
    static constexpr float COOLDOWN_SMALL_COEF = 1.0f / 4.0f;

    explicit DefaultObs(size_t max_players_per_team = 4, uint8_t tick_skip = 8, uint32_t seed = std::random_device{}());

    /**
     * @brief Get the size of the obs.
     * 
     * @return size_t - The size of the obs.
     */
    [[nodiscard]] size_t get_obs_size() const;

    /**
     * @brief Reset's the obs builder to initial state.
     */
    void reset();

    /**
     * @brief Randomizes car indices for each team.
     * 
     * @param agents The list of agents in the env.
     */
    void team_indices_rand(const std::vector<env::AgentMeta>& agents);

    /**
     * @brief Writes observation in-place. Returns X-Mirror status of this state.
     * 
     * @param arena_state The state of the arena containing all values from the FFI needed for obs construction.
     * @param agents A list of all the agents in this environment and their corresponding information.
     * @param agent_idx The agent to build the obs for.
     * @param out_buffer The float buffer to store the output of the obs. In this case it is a pointer to within a larger buffer.
     * @return true If the agent IS viewing a X-mirrored state. 
     * @return false If the agent IS NOT viewing a X-mirrored state.
     */
    bool build_obs(
        const ffi::ArenaState& arena_state,
        const std::vector<env::AgentMeta>& agents,
        uint32_t agent_idx,
        float* out_buffer
    );

    /**
     * @brief Forces a full ball reprediction whenever this many prediction updates pass without one. 0 turns it off.
     *
     * Only for benchmarking: it stands in for the repredictions of a bot that keeps touching the ball,
     * which make up a large share of the env cost.
     */
    void set_min_repred_interval(uint32_t interval) { min_repred_interval_ = interval; }

    /**
     * @brief Restarts the random number generator from `seed`, as if the obs builder had just been built with it.
     */
    void reseed(uint32_t seed) { rng_.seed(seed); }

    /**
     * @brief Full ball repredictions since the last call, then clears the count.
     */
    [[nodiscard]] uint64_t take_repredictions() { return std::exchange(repredictions_, 0); }

private:
    size_t max_players_per_team_;
    uint8_t tick_skip_;
    std::mt19937 rng_;

    ffi::BallSimArenaPtr ball_pred_arena_;

    // Holds ball prediction data for this obs builder (1 per env).
    std::vector<ffi::BallSimBallState> ball_pred_;

    // Indices to skip to for ball prediction.
    std::array<size_t, BALL_PRED_TIMES_COUNT> ball_pred_indices_{};
    size_t ball_pred_buffer_size_ = 0;

    ffi::BallSimBallState state_to_verify_{};
    size_t ball_pred_head_ = 0;

    // Tracks the last arena tick that the prediction was updated to avoid unnecessary repredictions.
    uint64_t tick_last_updated_ball_pred_ = UINT64_MAX;

    // Benchmark only, see `set_min_repred_interval`.
    uint32_t min_repred_interval_ = 0;
    uint32_t updates_since_repred_ = 0;

    uint64_t repredictions_ = 0; // Since the last `take_repredictions`.

    // These are the lightweight buffers to shuffle when inserting cars into the obs.
    std::vector<uint32_t> team_A_indices_;
    std::vector<uint32_t> team_B_indices_;


    // Ball Sim helpers.
    bool exceeds_moe(const float& a, const float& b, const float& moe) const;
    bool needs_repred(const ffi::BallSimBallState& curr_arena_ball_state) const;
    void pred_ballsim(const ffi::BallSimBallState& curr_arena_ball_state, uint64_t ticks_at_update);

    // Obs writer helpers.
    // All of these methods will, as their name says, write their values into the obs pointer and increment it.
    void write_pos(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_vel(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_ang_vel(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_dir(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_right_dir(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;

    void write_ball_pred(float*& ptr, const float* agent_pos, const float* agent_vel, bool invert_team, bool invert_x);
    void write_car(float*& ptr, const ffi::ArenaState& arena_state, uint32_t target_car_id, const float* agent_pos, const float* agent_vel, bool invert_team, bool invert_x, bool is_agent) const;
    void write_empty_car(float*& ptr) const;
};

} // namespace buta_ppo::obs