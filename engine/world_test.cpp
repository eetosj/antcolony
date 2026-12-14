#include "colony/world.hpp"
#include <iostream>
using namespace colony::world;
int main() {
  Config c;
  c.width = 30;
  c.height = 10;
  c.dt = 0.1;
  c.acceleration = 1000;
  c.mark_rate = 1000;
  c.half_life = 1;
  c.diffusion = 4;
  World world(c, {{{15, 0}, {15, 10}}},
              {{0, {11, 5}, 0}, {1, {19, 5}, 3.141592653589793}});
  std::array<Action, 2> cmd{};
  cmd[0][Mark] = 1;
  cmd[0][Thrust] = cmd[1][Thrust] = 1;
  world.step(cmd.data(), 2);
  check(world.workers()[0].p.x <= 15 - c.radius + 1e-10, "Wall collision");
  check(world.workers()[1].p.x >= 15 + c.radius - 1e-10, "Wall collision");
  check(world.total_signal() == 1, "Deposit");
  cmd[0][Mark] = 0;
  auto checkpoint = world.snapshot();
  for (int t = 0; t < 10; ++t)
    world.step(cmd.data(), 2);
  check(std::abs(world.total_signal() - 0.5) < 1e-12, "Decay");
  check(world.sample({15.3, 5}) == 0, "Leak");
  world.audit(true);
  world.restore(checkpoint);
  check(world.tick() == 1 && world.total_signal() == 1, "Restore");
  c.diffusion = 0;
  World peers(c, {},
              {{7, {12, 5}, 0, 0.3, 1, {0.22, 0.10}}, {8, {13.5, 5}, 0}});
  cmd = {};
  cmd[0][Release] = cmd[1][Accept] = 1;
  peers.step(cmd.data(), 2);
  check(peers.workers()[1].crop.volume > 0, "Transfer");
  peers.audit(true);
  World meeting(c, {}, {{9, {12, 5}, 0}, {4, {18, 5}, 3.141592653589793}});
  cmd = {};
  cmd[0][Thrust] = cmd[1][Thrust] = 1;
  for (int i = 0; i < 20; ++i)
    meeting.step(cmd.data(), 2);
  check(meeting.workers()[0].p.x - meeting.workers()[1].p.x >=
            2 * c.radius - 1e-9,
        "Pair tunnelling");
  World stack(c, {},
              {{0, {3, c.radius}, -0.75}, {1, {3, 3 * c.radius}, -0.75}});
  stack.step(cmd.data(), 2);
  const auto &bottom = stack.workers()[0].p;
  const auto &top = stack.workers()[1].p;
  check(bottom.x > 4 && top.x > 4 && bottom.y >= c.radius - 1e-9 &&
            top.y - bottom.y >= 2 * c.radius - 1e-9,
        "Free tangent blocked by normal pressure");
  std::cout << "World tests passed\n";
}
