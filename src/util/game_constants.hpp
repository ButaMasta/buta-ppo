// buta-ppo/src/util/game_constants.hpp
#pragma once

// Rocket League's field and physics values, in uu and uu/s. Names follow RLGym's `common_values`.
namespace buta_ppo::util::game {

// The side walls are at x = ±SIDE_WALL_X, and the back of each goal's net at y = ±BACK_NET_Y.
inline constexpr float SIDE_WALL_X = 4096.0f;
inline constexpr float BACK_NET_Y = 6000.0f;
inline constexpr float CEILING_Z = 2044.0f;
inline constexpr float GOAL_HEIGHT = 642.775f;

inline constexpr float CAR_MAX_SPEED = 2300.0f;
inline constexpr float BALL_MAX_SPEED = 6000.0f;

} // namespace buta_ppo::util::game
