#include "colony/engine.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok) {
  if (!ok)
    throw std::runtime_error("Engine test failed");
}
void smoke(const std::string &backend) {
  // 0 -> 1, inhibitory feedback from 1, isolated input 2.
  int row[] = {0, 1, 2, 2}, col[] = {1, 0};
  float w[] = {-1, 1};
  colony::GraphView graph{3, 2, row, col, w};
  const int b = 65;
  colony::Engine engine(graph, {b, {0, 2}, {1, 0}, backend, 1});
  std::vector<float> state(3 * b), input(2 * b), out(2 * b);
  input.at(64) = 1;
  engine.advance(input.data(), 1, out.data());
  const float first = 0.5f * std::tanh(1.0f);
  require(out[64] == 0 && std::abs(out[b + 64] - first) < 1e-6f);
  auto ticks = engine.snapshot(state.data());
  require(ticks == 1);
  engine.advance(input.data(), 1, out.data());
  require(std::abs(out[64] - 0.5f * std::tanh(0.9f * first)) < 1e-6f);
  require(out[0] == 0 && out[b] == 0);
  auto replay = out;
  engine.reset();
  engine.restore(state.data(), ticks);
  engine.advance(input.data(), 1, out.data());
  require(out == replay && engine.ticks() == 2);
  bool rejected = false;
  try {
    engine.advance(input.data(), 0, out.data());
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && engine.ticks() == 2);
  std::cout << backend << " passed\n";
}
} // namespace
int main() {
  smoke("cpu");
  if (colony::cuda_available())
    smoke("cuda");
}
