// Conditional replay for a narrow family of leaky integrate-and-fire models.
// The equations and parameter choices follow Shiu et al. (Nature, 2024).
// Independent implementation. See spike-design.md for the scope of the test.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int delay_ticks = 18, refractory_ticks = 22;
constexpr double increment = 0.275;           // mV per signed connection count
constexpr double threshold = 7.0;             // mV above rest
constexpr double tau_v = 200.0, tau_g = 50.0; // 0.1 ms ticks
struct State {
  double v = 0.0, g = 0.0;
  int tick = 0, predicted = -1, blocked_until = 0;
};

struct Solver {
  std::vector<double> dv, dg;
  explicit Solver(int ticks) : dv(ticks + 1), dg(ticks + 1) {
    for (int i = 0; i <= ticks; ++i) {
      dv[i] = std::exp(-i / tau_v);
      dg[i] = std::exp(-i / tau_g);
    }
  }
  double voltage(const State &s, int dt) const {
    return s.v * dv[dt] + (s.g / 3.0) * (dv[dt] - dg[dt]);
  }
  // A subthreshold voltage can cross only while the driving current
  // exceeds threshold. Solve for a possible peak, then locate the earliest
  // discrete crossing on the increasing part of the curve.
  int first_crossing(const State &s, int limit) const {
    if (s.g <= threshold || limit < 1)
      return -1;
    double a = 0.25 * (3 * s.v + s.g);
    // Peak voltage is a*cbrt(a/g). Use the equivalent polynomial bound.
    if (a <= 0.0 || a * a * a * a < (threshold * threshold * threshold) * s.g *
                                        (1.0 - 1e-12))
      return -1;
    double peak = std::log(s.g / a) / (1. / tau_g - 1. / tau_v);
    int hi = std::min(int(std::ceil(peak)), limit);
    if (hi < 1)
      return -1;
    if (voltage(s, hi) <= threshold) {
      --hi;
      if (hi < 1 || voltage(s, hi) <= threshold)
        return -1;
    }
    int lo = 1;
    while (lo < hi) {
      int m = (lo + hi) / 2;
      if (voltage(s, m) > threshold)
        hi = m;
      else
        lo = m + 1;
    }
    return hi;
  }
};
} // namespace

// CSR is outgoing, i.e. row=presynaptic. Python validates the arrays.
// Inputs are the only externally clamped neurons. Outputs exclude inputs.
// A cap guards the experiment against an unexpectedly dense cascade.
extern "C" int replay(int n, int ticks, const int *ptr, const int *dest,
                      const int *signed_counts, const uint8_t *clamped,
                      int forced_size, const int *force_t, const int *force_i,
                      int capacity, int *spike_t, int *spike_i, int64_t *stats,
                      double gain) {
  try {
    Solver ode(ticks);
    std::vector<State> cell(n);
    std::vector<std::vector<int>> due(ticks), spikes(ticks);
    std::vector<int> seen(n, -1), touched;
    std::vector<int64_t> incoming(n, 0);
    for (int i = 0; i < forced_size; ++i)
      spikes[force_t[i]].push_back(force_i[i]);
    int written = 0;
    int64_t traversed = 0, updated = 0, scheduled = 0;
    for (int t = 0; t < ticks; ++t) {
      // Old predictions become stale after an intervening input.
      for (int i : due[t]) {
        State &s = cell[i];
        if (s.predicted != t)
          continue;
        if (written >= capacity)
          return -1;
        spike_i[written] = i;
        spike_t[written++] = t;
        spikes[t].push_back(i);
        s = State{};
        s.tick = t;
        s.blocked_until = t + refractory_ticks;
      }
      if (t < delay_ticks)
        continue;
      touched.clear();
      for (int j : spikes[t - delay_ticks]) {
        traversed += ptr[j + 1] - ptr[j];
        for (int e = ptr[j]; e < ptr[j + 1]; ++e) {
          const int i = dest[e];
          if (clamped[i] || cell[i].blocked_until > t)
            continue;
          if (seen[i] != t) {
            seen[i] = t;
            touched.push_back(i);
            incoming[i] = 0;
          }
          incoming[i] += signed_counts[e];
        }
      }
      updated += touched.size();
      for (int i : touched) {
        State &s = cell[i];
        const int dt = t - s.tick;
        s.v = ode.voltage(s, dt);
        s.g = s.g * ode.dg[dt] + increment * gain * incoming[i];
        s.tick = t;
        int next = ode.first_crossing(s, ticks - 1 - t);
        s.predicted = next < 0 ? -1 : t + next;
        if (next > 0) {
          due[s.predicted].push_back(i);
          ++scheduled;
        }
      }
    }
    stats[0] = traversed;
    stats[1] = updated;
    stats[2] = scheduled;
    return written;
  } catch (...) {
    return -2;
  }
}
