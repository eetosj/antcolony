#include "colony/world.hpp"

namespace colony::world {
namespace {
// SplitMix64 output permutation. A draw is a function of its address. Adding a
// worker, an observation or a disabled event cannot shift another random
// stream.
Tick mix(Tick x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
double relax(double old, double innovation, double dt, double tau) {
  const double a = std::exp(-dt / tau);
  return old * a + std::sqrt(1 - a * a) * innovation;
}
} // namespace
Tick key(Tick seed, Tick tick, int id, Tick channel) {
  return mix(mix(seed) ^ mix(tick + 0x9abc1aaabc244ce1ULL) ^
             mix(Tick(id) + 0xa4eb74859320acb7ULL) ^
             mix(channel + 0x58ab237bb145fc53ULL));
}
double uniform(Tick seed, Tick tick, int id, Tick channel) {
  return (double(key(seed, tick, id, channel) >> 12) + 0.5) * 0x1.0p-52;
}

Action comparison(const Tuning &p, Memory &m, const Observation &o, double dt,
                  double max_speed, double max_yaw, Tick seed, Tick tick,
                  int id) {
  // Analytical control only. Contrast and turn reflexes operate on egocentric
  // samples. Each worker has its own persistent speed, turn and pause
  // histories.
  const auto draw = [&](Tick channel) {
    return uniform(seed, tick, id, channel);
  };
  const double r = std::sqrt(-2 * std::log(draw(1))),
               a = 6.283185307179586 * draw(2);
  m.forward_noise = relax(m.forward_noise, r * std::cos(a), dt, p.speed_tau);
  m.turn_noise =
      relax(m.turn_noise, r * std::sin(a) * m.reflection, dt, p.noise_tau);
  m.rest = std::max(0., m.rest - dt);
  if (m.rest == 0 && draw(3) < -std::expm1(-dt * p.pause_rate))
    m.rest = -p.pause_time * std::log(draw(4));
  if (m.pivot == 0 && draw(5) < -std::expm1(-dt * p.reversal_rate))
    m.pivot = m.reflection * (draw(6) > 0.5 ? 1 : -1) * (2.4 + 1.1 * draw(7)) /
              max_yaw;

  const double trail =
      (o[TrailL] - o[TrailR]) / (p.threshold + o[TrailL] + o[TrailR]);
  const double walls = o[WallR] - o[WallL], peers = o[PeerR] - o[PeerL];
  // Compare recent ipsilateral touch with present contact. A receding edge
  // can elicit a turn back toward it, with no view of the junction geometry.
  const double lost =
      std::max(0., m.left - o[SideL]) - std::max(0., m.right - o[SideR]);
  const double gain = -std::expm1(-dt / p.edge_tau);
  m.left += gain * (o[SideL] - m.left);
  m.right += gain * (o[SideR] - m.right);
  // A bounded actuator still permits heavier tails than Gaussian yaw noise.
  const double wander =
      m.turn_noise * (1 + p.burst * std::max(0., std::abs(m.turn_noise) - 1.));
  double turn = p.trail_gain * trail + p.wall_gain * walls +
                p.adhesion * (o[SideL] - o[SideR]) + p.edge_gain * lost +
                p.peer_gain * peers + p.noise * m.turn_scale * wander;
  double speed =
      p.cruise * m.speed_scale * std::exp(p.speed_sigma * m.forward_noise);
  speed *= 1 - 0.65 * std::min(o[WallR], o[WallL]);
  if (m.rest > 0)
    speed = 0;
  if (m.pivot != 0) {
    speed *= 0.22;
    turn = std::copysign(max_yaw, m.pivot);
    m.pivot = std::copysign(std::max(0., std::abs(m.pivot) - dt), m.pivot);
  }
  bool feed = o[Food] > 0 && o[Stretch] < 1 - 1e-10;
  bool unload = o[Nest] > 0 && o[Stretch] > 1e-10;
  if (feed || unload) {
    speed = 0;
    turn = 0;
  }
  const double mark =
      (!feed && !unload && o[Stretch] > 0.05) ? p.mark_effort : 0.;
  return {unit(speed / max_speed), clamp(turn / max_yaw),          double(feed),
          double(unload),          double(!unload && o[Nest] > 0), unit(mark)};
}
} // namespace colony::world
