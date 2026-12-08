// buta-ppo/src/rl/rating.hpp
#pragma once

#include <numbers>
#include <vector>

namespace buta_ppo::rl {

// The learner's results against one anchor, whose rating is frozen.
struct AnchorResult {
    double rating = 0.0;
    int wins = 0;
    int losses = 0;
    int draws = 0;
};

inline constexpr double ELO_PER_RATING = 400.0 / std::numbers::ln10;

// In Bradley-Terry units, where a rating difference d wins with probability sigmoid(d). Multiply by `ELO_PER_RATING`
// for Elo. `std_error` is 1 / sqrt(information) at the fitted rating.
struct RatingFit {
    double rating = 0.0;
    double std_error = 0.0;
};

// Fits the learner's rating against frozen anchors. Each anchor also gets `virtual_draws` draws, which keeps the
// rating finite when the learner wins or loses every game.
RatingFit fit_learner_rating(const std::vector<AnchorResult>& anchors, double start_rating, int virtual_draws);

} // namespace buta_ppo::rl
