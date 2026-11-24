// buta-ppo/src/util/game_constants.hpp
#pragma once

// Rocket League's field and physics values, in uu, uu/s, rad/s and seconds. Names follow RLGym's `common_values`
// where it has them.
namespace buta_ppo::util::game {

// Physics ticks per second.
inline constexpr float TICKS_PER_SECOND = 120.0f;

// The side walls are at x = ±SIDE_WALL_X, and the back of each goal's net at y = ±BACK_NET_Y.
inline constexpr float SIDE_WALL_X = 4096.0f;
inline constexpr float BACK_NET_Y = 6000.0f;
inline constexpr float CEILING_Z = 2044.0f;
inline constexpr float GOAL_HEIGHT = 642.775f;

inline constexpr float CAR_MAX_SPEED = 2300.0f;
inline constexpr float BALL_MAX_SPEED = 6000.0f;
inline constexpr float BALL_MAX_ANG_SPEED = 6.0f;

inline constexpr float MAX_BOOST = 100.0f;
inline constexpr float DEMO_RESPAWN_TIME = 3.0f;
inline constexpr float BIG_PAD_RESPAWN_TIME = 10.0f;
inline constexpr float SMALL_PAD_RESPAWN_TIME = 4.0f;

} // namespace buta_ppo::util::game
