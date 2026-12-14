#include "colony/world.hpp"

namespace colony::world {
namespace {
// Fraction of a linear sweep inside a disk (also used in relative coordinates).
double dwell(Point p, Point delta, double radius) {
  const double a = delta.norm2(), b = p.dot(delta),
               c = p.norm2() - radius * radius;
  if (a < 1e-24)
    return c <= 0 ? 1. : 0.;
  const double disc = b * b - a * c;
  if (disc <= 0)
    return 0;
  const double root = std::sqrt(disc);
  return unit((-b + root) / a) - unit((-b - root) / a);
}
} // namespace

// Project a proposed displacement onto local half-planes n.v >= -slack.
// The closest point is the proposal, a point on one face, or a vertex.
// For each face, intersect its tangent line with the other half-planes,
// then clamp the tangential component to that interval. Zero is feasible.
Point World::slide(int i, double limit) const {
  const Point proposed = delta[i];
  const int head = affected[i];
  bool feasible = true;
  for (int k = head; k >= 0; k = bounds[k].next)
    if (proposed.dot(bounds[k].normal) < -bounds[k].slack)
      feasible = false;
  if (feasible)
    return proposed;
  Point best{};
  double error = proposed.norm2();
  for (int k = head; k >= 0; k = bounds[k].next) {
    const auto &face = bounds[k];
    Point base = face.normal * (-face.slack);
    Point tangent = face.normal.left();
    double lo = -limit, hi = limit;
    for (int j = head; j >= 0; j = bounds[j].next) {
      if (j == k)
        continue;
      const auto &other = bounds[j];
      double slope = other.normal.dot(tangent);
      double intercept = -other.slack - other.normal.dot(base);
      if (slope > 0)
        lo = std::max(lo, intercept / slope);
      else if (slope < 0)
        hi = std::min(hi, intercept / slope);
      else if (intercept > 0) {
        lo = hi + 1;
        break;
      }
    }
    if (lo > hi)
      continue;
    auto candidate = base + tangent * std::clamp(proposed.dot(tangent), lo, hi);
    const double change = (proposed - candidate).norm2();
    if (change < error) {
      best = candidate;
      error = change;
    }
  }
  if (best.norm2() > limit * limit)
    best = best * (limit / best.length());
  return best;
}

void World::resolve() {
  // Tangent planes at the *start* of this substep separate every pair of
  // swept disks. A feasible endpoint then guarantees a collision-free chord.
  // Max displacement is 0.45 radii, hence a three-radius search suffices.
  const double r = cfg.radius, limit = cfg.max_speed * cfg.dt / substeps;
  const int n = int(bodies.size());
  planes.clear();
  auto wall = [&](int i, Point normal, double clearance) {
    if (clearance <= limit)
      planes.push_back({i, -1, normal, std::max(0., clearance)});
  };
  for (int i = 0; i < n; ++i) {
    const Point p = bodies[i].p;
    wall(i, {1, 0}, p.x - r);
    wall(i, {-1, 0}, cfg.width - p.x - r);
    wall(i, {0, 1}, p.y - r);
    wall(i, {0, -1}, cfg.height - p.y - r);
    for (const auto &edge : arena.walls) {
      const auto v = edge.from(p);
      if (v.norm2() > (r + limit) * (r + limit))
        continue;
      double d = v.length();
      wall(i, v * (1 / d), d - r);
    }
  }
  for (auto [i, j] : pairs) {
    const Point v = bodies[i].p - bodies[j].p;
    const double d = v.length();
    if (d <= 2 * (r + limit))
      planes.push_back({i, j, v * (1 / d), std::max(0., d - 2 * r)});
  }
  if (planes.empty())
    return;
  auto violation = [&](const Plane &plane) {
    auto [i, j, normal, slack] = plane;
    return -(delta[i] - (j < 0 ? Point{} : delta[j])).dot(normal) - slack;
  };
  // Jacobi updates read the same candidate vector. Projection is symmetric
  // for two equal bodies. Corrections are capped to retain the sweep bound.
  for (int pass = 0; pass < 40; ++pass) {
    std::fill(correction.begin(), correction.end(), Point{});
    std::fill(affected.begin(), affected.end(), 0);
    bool changed = false;
    for (const auto &plane : planes) {
      const double push = violation(plane);
      if (push <= 0)
        continue;
      changed = true;
      const auto [i, j, normal, slack] = plane;
      Point impulse = normal * ((push + 1e-12) * (j < 0 ? 1. : 0.5));
      correction[i] = correction[i] + impulse;
      ++affected[i];
      if (j >= 0) {
        correction[j] = correction[j] - impulse;
        ++affected[j];
        outcomes[i].collision = outcomes[j].collision = true;
      } else
        outcomes[i].wall = true;
    }
    if (!changed)
      return;
    for (int i = 0; i < n; ++i)
      if (affected[i]) {
        delta[i] = delta[i] + correction[i] * (1. / affected[i]);
        if (delta[i].norm2() > limit * limit)
          delta[i] = delta[i] * (limit / delta[i].length());
      }
  }
  // Dense stacks can take many Jacobi iterations. Give each endpoint
  // half of each remaining pair clearance as a conservative fallback.
  // Rejecting the entire displacement would also erase free sliding.
  bounds.clear();
  std::fill(affected.begin(), affected.end(), -1);
  auto append = [&](int i, Point normal, double slack) {
    bounds.push_back({normal, std::max(0., slack - 1e-12), affected[i]});
    affected[i] = int(bounds.size() - 1);
  };
  for (auto [i, j, normal, slack] : planes) {
    append(i, normal, j < 0 ? slack : slack * 0.5);
    if (j >= 0)
      append(j, normal * (-1.), slack * 0.5);
  }
  // Only a clipped worker can create a new violation. Each is clipped at
  // most once. Apply each wave together, independent of plane visitation.
  bool changed;
  do {
    changed = false;
    for (const auto &plane : planes)
      if (violation(plane) > 1e-14) {
        for (auto i : {plane.i, plane.j}) {
          if (i < 0 || affected[i] < 0)
            continue;
          correction[i] = slide(i, limit);
          affected[i] = -2;
        }
        changed = true;
      }
    if (changed) {
      bool clipped = false;
      for (int i = 0; i < n; ++i)
        if (affected[i] == -2) {
          delta[i] = correction[i];
          affected[i] = -1;
          clipped = true;
        }
      check(clipped, "Contact projection did not converge");
    }
  } while (changed);
}

void World::move(const Action *commands) {
  const int n = int(bodies.size());
  const double h = cfg.dt / substeps;
  std::fill(meal_time.begin(), meal_time.end(), 0.);
  std::fill(nest_time.begin(), nest_time.end(), 0.);
  for (int i = 0; i < n; ++i) {
    auto &b = bodies[i];
    path[i] = b.p;
    final_speed[i] =
        b.motor + clamp(commands[i][Thrust] * cfg.max_speed - b.motor,
                        cfg.acceleration * cfg.dt);
    b.yaw = commands[i][Turn] * cfg.max_yaw;
  }
  for (int s = 0; s < substeps; ++s) {
    if (s > 0)
      find_pairs();
    for (int i = 0; i < n; ++i) {
      auto &b = bodies[i];
      const double v =
          b.motor + (final_speed[i] - b.motor) * (s + 0.5) / substeps;
      delta[i] = heading(b.angle + 0.5 * b.yaw * h) * (v * h);
    }
    resolve();
    for (int i = 0; i < n; ++i) {
      auto &b = bodies[i];
      auto &out = outcomes[i];
      auto next = b.p + delta[i];
      if (nearby[i] >= 0) {
        const auto &f = sources[nearby[i]];
        if (arena.clear(b.p, f.p) && arena.clear(next, f.p))
          meal_time[i] += h * dwell(b.p - f.p, delta[i], cfg.radius + f.radius);
      }
      if (obs[i][Nest] && arena.clear(b.p, nest.p) && arena.clear(next, nest.p))
        nest_time[i] +=
            h * dwell(b.p - nest.p, delta[i], cfg.radius + nest.radius);
      b.angle = std::remainder(b.angle + b.yaw * h, 6.283185307179586);
      path[(s + 1) * n + i] = b.p = next;
      out.distance += delta[i].length();
    }
  }
  for (int i = 0; i < n; ++i) {
    auto &b = bodies[i];
    b.speed = outcomes[i].distance / cfg.dt;
    b.motor = final_speed[i];
    if (outcomes[i].wall)
      emit({Kind::Wall, b.id, -1, {}, 0, path[i], b.p});
  }
}

void World::transact(const Action *commands) {
  const int n = int(bodies.size());
  claims.clear();
  std::fill(taken.begin(), taken.end(), false);
  std::fill(holders.begin(), holders.end(), 0);
  for (int i = 0; i < n; ++i) {
    auto &b = bodies[i];
    b.intake = 0;
    b.exchange = 0;
    if (nearby[i] >= 0 && meal_time[i] > 0 && commands[i][Drink] > 0 &&
        cfg.intake_rate > 0 && b.crop.volume < b.capacity) {
      auto &s = sources[nearby[i]];
      const bool hold = b.feeding == s.id;
      // Preserve current bouts. Simultaneous new claimants draw unbiased keys.
      claims.push_back(
          {nearby[i], i, hold ? 0 : 1, key(cfg.seed, time, b.id, 11)});
    } else if (nest_time[i] > 0 && commands[i][Release] > 0 &&
               b.crop.volume > 0) {
      claims.push_back({-1, i, 0, key(cfg.seed, time, b.id, 12)});
    }
    b.feeding = -1;
  }
  std::sort(claims.begin(), claims.end(), [](auto &a, auto &b) {
    if (a.source != b.source)
      return a.source < b.source;
    if (a.j != b.j)
      return a.j < b.j;
    return a.priority < b.priority;
  });
  for (auto [src, i, waiting, priority] : claims) {
    auto &b = bodies[i];
    if (src < 0) {
      double room = std::max(0., nest.capacity - nest.contents.volume);
      auto q = b.crop.draw(
          std::min(room, cfg.store_rate * commands[i][Release] * nest_time[i]));
      if (q.volume > 0) {
        taken[i] = true;
        nest.contents.add(q);
        b.exchange = -q.volume;
        emit({Kind::Store, b.id, -1, q, 0, path[i], b.p});
      }
      continue;
    }
    auto &f = sources[src];
    if (holders[src] >= f.slots || f.stock.volume <= 0) {
      outcomes[i].waiting = true;
      emit({Kind::Queue, b.id, f.id, {}, 0, path[i], b.p});
      continue;
    }
    const double amount = std::min(b.capacity - b.crop.volume,
                                   cfg.intake_rate * b.intake_scale *
                                       meal_time[i] * commands[i][Drink]);
    auto q = f.stock.draw(amount);
    if (q.volume <= 0)
      continue;
    ++holders[src];
    taken[i] = true;
    b.feeding = f.id;
    b.intake = q.volume;
    b.crop.add(q);
    emit({Kind::Drink, b.id, f.id, q, 0, path[i], b.p});
    if (f.refill) {
      f.stock.add(q);
      budget.added.add(q);
      emit({Kind::Refill, -1, f.id, q, 0, f.p, f.p});
    }
  }
  // A body participates in at most one accepted transaction per tick.
  std::sort(contacts.begin(), contacts.end(),
            [](auto &a, auto &b) { return a.priority < b.priority; });
  for (auto [src, i, j, priority] : contacts) {
    if (taken[i] || taken[j])
      continue;
    auto willingness = [&](int a, int b) {
      return bodies[a].crop.volume > 0 &&
                     bodies[b].crop.volume < bodies[b].capacity
                 ? std::min(commands[a][Release], commands[b][Accept])
                 : 0.;
    };
    double give = willingness(i, j), receive = willingness(j, i);
    if (receive > give || (receive == give && (priority & 1))) {
      std::swap(i, j);
      give = receive;
    }
    if (!give)
      continue;
    auto &donor = bodies[i];
    auto &dest = bodies[j];
    double duration = 0;
    for (int s = 0; s < substeps; ++s) {
      const auto *old = &path[s * n];
      const auto *next = old + n;
      if (!arena.clear(old[i], old[j]) || !arena.clear(next[i], next[j]))
        continue;
      auto v = old[i] - old[j];
      duration +=
          cfg.dt / substeps * dwell(v, next[i] - next[j] - v, cfg.contact);
    }
    auto q = donor.crop.draw(std::min(cfg.transfer_rate * duration * give,
                                      dest.capacity - dest.crop.volume));
    if (q.volume > 0) {
      dest.crop.add(q);
      taken[i] = taken[j] = true;
      donor.exchange = -q.volume;
      dest.exchange = q.volume;
      emit({Kind::Transfer, donor.id, dest.id, q, 0, donor.p, dest.p});
    }
  }
}

void World::update_field(const Action *commands) {
  const int n = int(bodies.size());
  if (signal > 0) {
    const double next = cfg.half_life > 0
                            ? signal * std::exp2(-cfg.dt / cfg.half_life)
                            : signal;
    budget.evaporated += signal - next;
    signal = next;
    surface.evolve(time + 1);
  }
  for (int i = 0; i < n; ++i) {
    auto &b = bodies[i];
    const double exposure = cfg.marks_per_mm ? outcomes[i].distance : cfg.dt;
    const double lambda = cfg.mark_rate * commands[i][Mark] * exposure;
    if (lambda <= 0 || cfg.mark_mass == 0 ||
        uniform(cfg.seed, time, b.id, 10) >= -std::expm1(-lambda))
      continue;
    const double length = outcomes[i].distance;
    if (length < 1e-14)
      surface.deposit(arena, b.p, time + 1, cfg.mark_mass);
    else
      for (int s = 0; s < substeps; ++s) {
        const auto a = path[s * n + i], z = path[(s + 1) * n + i];
        double d = (z - a).length();
        if (d > 0)
          surface.stroke(arena, a, z, time + 1, cfg.mark_mass * (d / length));
      }
    budget.laid += cfg.mark_mass;
    signal += cfg.mark_mass;
    outcomes[i].deposit = cfg.mark_mass;
    emit({Kind::Deposit, b.id, -1, {}, cfg.mark_mass, path[i], b.p});
  }
}
} // namespace colony::world
