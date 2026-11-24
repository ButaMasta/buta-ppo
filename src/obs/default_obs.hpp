// buta-ppo/src/obs/default_obs.hpp
#pragma once

#include "buta_ppo/ffi.h"
#include "util/game_constants.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace buta_ppo::env { struct AgentMeta; }

namespace buta_ppo::obs {

/**
 * @brief Builds each agent's observation: the ball now and at 6 predicted times, the boost pad timers, the agent's
 * car, then the other car slots, teammates first.
 *
 * Everything is seen from the agent's side. Orange sees the field rotated 180° so both teams attack +Y, and an agent
 * on the negative X half sees it mirrored in X, so it's always on the positive half. `build_obs` returns that mirror
 * flag so the env can mirror the chosen action back. Models are trained against this exact layout, so retrain after
 * changing it (see docs/deploying.md).
 */
class DefaultObs {
public:
    static constexpr size_t AGENT_CAR_OBS = 25;
    static constexpr size_t OTHER_CAR_OBS = 31;
    static constexpr size_t BALL_OBS = 15;

    static constexpr size_t BALL_PRED_TIMES_COUNT = 6;
    // Seconds ahead to show the predicted ball. Each rounds to a whole number of steps, at least 1, so 0.01 means the
    // next step and 0.5 is ~0.53 s at tick skip 8.
    static constexpr float BALL_PRED_TIMES[BALL_PRED_TIMES_COUNT] = {0.01f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f};

    // How far the real ball may drift from its prediction (per component, in uu, uu/s and rad/s) before the whole
    // prediction is redone.
    static constexpr float POS_MOE = 1.0f;
    static constexpr float VEL_MOE = 3.5f;
    static constexpr float ANG_VEL_MOE = 1.5f;

    static constexpr size_t BOOST_PADS_BIG_COUNT = 6;
    static constexpr size_t BOOST_PADS_SMALL_COUNT = 28;
    static constexpr size_t BOOST_PAD_OBS = BOOST_PADS_BIG_COUNT + BOOST_PADS_SMALL_COUNT;

    // Each pad's index when mirrored in X. Pads are sorted by Y then X, so mirroring swaps the pads that share a Y,
    // and pads on the center line (x = 0) map to themselves.
    static constexpr size_t BIG_PAD_INVERT_X[BOOST_PADS_BIG_COUNT] = {1, 0, 3, 2, 5, 4};
    static constexpr size_t SMALL_PAD_INVERT_X[BOOST_PADS_SMALL_COUNT] = {
        0, 2, 1, 4, 3, 5, 7, 6, 9, 8, 11, 10, 12, 14, 13, 15,
        17, 16, 19, 18, 21, 20, 22, 24, 23, 26, 25, 27
    };

    static constexpr float POS_COEF_X = 1.0f / util::game::SIDE_WALL_X;
    static constexpr float POS_COEF_Y = 1.0f / util::game::BACK_NET_Y;
    static constexpr float POS_COEF_Z = 1.0f / util::game::CEILING_Z;
    // Cars' velocities use the ball's scale too, so car and ball velocities stay comparable for the network.
    static constexpr float VEL_COEF = 1.0f / util::game::BALL_MAX_SPEED;
    static constexpr float ANG_VEL_COEF = 1.0f / util::game::BALL_MAX_ANG_SPEED;
    static constexpr float BOOST_COEF = 1.0f / util::game::MAX_BOOST;
    static constexpr float DEMO_COEF = 1.0f / util::game::DEMO_RESPAWN_TIME;
    static constexpr float COOLDOWN_BIG_COEF = 1.0f / util::game::BIG_PAD_RESPAWN_TIME;
    static constexpr float COOLDOWN_SMALL_COEF = 1.0f / util::game::SMALL_PAD_RESPAWN_TIME;

    explicit DefaultObs(size_t max_players_per_team = 4, uint8_t tick_skip = 8, uint32_t seed = std::random_device{}());

    [[nodiscard]] size_t get_obs_size() const;

    // Call at the start of each episode, so the first obs updates the ball prediction even if the arena's tick count
    // hasn't moved.
    void reset();

    // Puts each team's cars into obs slots in a random order, empty slots included, so the policy can't rely on a slot
    // order. Call once per episode after the cars are added. Throws if a team has more cars than max_players_per_team.
    void shuffle_car_slots(const std::vector<env::AgentMeta>& agents);

    /**
     * @brief Writes the obs of `agents[agent_idx]` to `out_buffer` (`get_obs_size()` floats). The first call in a tick
     * also updates the ball prediction.
     *
     * @return Whether the agent sees the field mirrored in X. If so, its action's steer, yaw and roll must be negated.
     */
    bool build_obs(
        const ffi::ArenaState& arena_state,
        const std::vector<env::AgentMeta>& agents,
        uint32_t agent_idx,
        float* out_buffer
    );

    // Forces a full ball reprediction whenever this many prediction updates pass without one, 0 to turn it off. Only
    // for benchmarking: it stands in for a bot that keeps touching the ball, whose repredictions are a large share of
    // the env cost.
    void set_min_repred_interval(uint32_t interval) { min_repred_interval_ = interval; }

    // Restarts the slot-shuffle RNG from `seed`, as if the obs builder had just been built with it.
    void reseed(uint32_t seed) { rng_.seed(seed); }

    // Full ball repredictions since the last call, then clears the count.
    [[nodiscard]] uint64_t take_repredictions() { return std::exchange(repredictions_, 0); }

private:
    size_t max_players_per_team_;
    uint8_t tick_skip_;
    std::mt19937 rng_;

    ffi::BallSimArenaPtr ball_pred_arena_;

    // Ring buffer of the predicted ball, one state per step ahead. `ball_pred_head_` is the next step.
    std::vector<ffi::BallSimBallState> ball_pred_;

    // Steps ahead of each `BALL_PRED_TIMES` entry.
    std::array<size_t, BALL_PRED_TIMES_COUNT> ball_pred_indices_{};
    size_t ball_pred_buffer_size_ = 0;

    // What the prediction says the ball will be at the next update. A real ball further off than the MOEs repredicts.
    ffi::BallSimBallState state_to_verify_{};
    size_t ball_pred_head_ = 0;

    // Arena tick of the last prediction update. Every agent's obs in a tick shares one update.
    uint64_t tick_last_updated_ball_pred_ = UINT64_MAX;

    // Benchmark only, see `set_min_repred_interval`.
    uint32_t min_repred_interval_ = 0;
    uint32_t updates_since_repred_ = 0;

    uint64_t repredictions_ = 0; // Since the last `take_repredictions`.

    // Car ids in slot order for each team, UINT32_MAX for an empty slot.
    std::vector<uint32_t> blue_slots_;
    std::vector<uint32_t> orange_slots_;

    // Ball Sim helpers.
    bool needs_repred(const ffi::BallSimBallState& curr_arena_ball_state) const;
    void pred_ballsim(const ffi::BallSimBallState& curr_arena_ball_state, uint64_t ticks_at_update);

    // Each writes its values at `ptr` and advances it. `invert_team` rotates the field 180°, `invert_x` mirrors it.
    void write_pos(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_vel(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_ang_vel(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_dir(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;
    void write_right_dir(float*& ptr, const float* vec, bool invert_team, bool invert_x) const;

    void write_ball_pred(float*& ptr, const float* agent_pos, const float* agent_vel, bool invert_team, bool invert_x);
    void write_car(float*& ptr, const ffi::ArenaState& arena_state, uint32_t target_car_id, const float* agent_pos,
                   const float* agent_vel, bool invert_team, bool invert_x, bool is_agent) const;
    void write_empty_car(float*& ptr) const;
};

} // namespace buta_ppo::obs
