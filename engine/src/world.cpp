#include "colony/world.hpp"

#include <limits>
#include <utility>

namespace colony::world {
namespace {
constexpr double tol = 1e-9;
void valid(Liquid q) {
  check(q.volume >= 0 && q.sugar >= 0 && std::isfinite(q.volume) &&
            std::isfinite(q.sugar) && (q.volume != 0 || q.sugar == 0),
        "Invalid liquid balance");
}
void equal(double a, double b) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a - b) > tol + 1e-8 * std::abs(a))
    throw std::logic_error("Unbalanced world ledger");
}
template <typename T> void canonical(std::vector<T> &rows) {
  std::sort(rows.begin(), rows.end(),
            [](auto &a, auto &b) { return a.id < b.id; });
  int previous = -1;
  for (auto &row : rows) {
    check(row.id > previous, "IDs must be unique nonnegative integers");
    previous = row.id;
  }
}
template <typename T> T &find_id(std::vector<T> &rows, int id) {
  for (auto &row : rows)
    if (row.id == id)
      return row;
  throw std::invalid_argument("Unknown ID");
}
} // namespace

Liquid Liquid::draw(double amount) {
  check(amount >= 0 && std::isfinite(amount), "Invalid draw");
  if (amount >= volume) {
    auto result = *this;
    *this = {};
    return result;
  }
  Liquid result{amount, sugar * (amount / volume)};
  volume -= result.volume;
  sugar -= result.sugar;
  return result;
}

World::World(Config c, std::vector<Segment> walls, std::vector<Body> population,
             std::vector<Source> food, Reservoir home, double background)
    : cfg(c), arena(cfg, std::move(walls)), surface(cfg, arena),
      bodies(std::move(population)), sources(std::move(food)), nest(home) {
  check(!bodies.empty() && bodies.size() <= 100000, "Invalid population");
  check(cfg.radius >= 0.05 &&
            cfg.radius <= std::min(cfg.width, cfg.height) * 0.5 &&
            cfg.max_speed > 0 && cfg.max_speed <= 1000 &&
            cfg.acceleration > 0 && cfg.acceleration <= 1e6 &&
            cfg.max_yaw > 0 && cfg.max_yaw <= 1000 && cfg.dt >= 1e-6,
        "Invalid dynamics");
  for (double x : {cfg.forward, cfg.lateral, cfg.touch, cfg.flank, cfg.contact,
                   cfg.mark_rate, cfg.mark_mass, cfg.intake_rate,
                   cfg.transfer_rate, cfg.store_rate})
    check(x >= 0 && x <= 1e6, "Invalid sensory range or rate");
  check(cfg.contact >= 2 * cfg.radius,
        "Encounter range smaller than body diameter");
  canonical(bodies);
  canonical(sources);
  validate_state();
  budget.initial = nest.contents;
  for (auto &f : sources)
    budget.initial.add(f.stock);
  for (auto &b : bodies)
    budget.initial.add(b.crop);
  surface.fill(background, 0);
  signal = budget.initial_signal = surface.sum(0);

  const int n = int(bodies.size());
  substeps =
      std::max(1, int(std::ceil(cfg.max_speed * cfg.dt / (0.45 * cfg.radius))));
  check(substeps <= 1024 && 1LL * n * (substeps + 1) <= 4000000,
        "Motion requires smaller timesteps");
  obs.resize(n);
  outcomes.resize(n);
  nearby.resize(n);
  delta.resize(n);
  correction.resize(n);
  affected.resize(n);
  final_speed.resize(n);
  meal_time.resize(n);
  nest_time.resize(n);
  taken.resize(n);
  path.resize(std::size_t(n) * (substeps + 1));
  claims.reserve(n);
  contacts.reserve(n);
  holders.resize(sources.size());
  bin_width = std::max(cfg.radius * 3, cfg.contact);
  nx = int(std::ceil(cfg.width / bin_width));
  const int ny = int(std::ceil(cfg.height / bin_width));
  check(1LL * nx * ny <= 16000000, "Collision bin budget exceeded");
  bin_head.resize(nx * ny, -1);
  previous_bin.resize(n);
  used_bins.reserve(n);
  pairs.reserve(n * 3);
  find_pairs();
  for (auto [i, j] : pairs)
    check((bodies[i].p - bodies[j].p).length() >= 2 * cfg.radius - tol,
          "Overlapping initial bodies");
  audit(true);
}

void World::validate_state() const {
  auto valid_place = [&](Point p, double radius) {
    check(arena.inside(p) && radius >= 0 && std::isfinite(radius),
          "Invalid zone");
    if (radius == 0)
      return;
    for (auto &wall : arena.walls)
      check(wall.from(p).length() > 1e-10, "Zone centred on wall");
  };
  valid_place(nest.p, nest.radius);
  valid(nest.contents);
  check(std::isfinite(nest.capacity) && nest.capacity >= nest.contents.volume,
        "Invalid nest capacity");
  for (const auto &f : sources) {
    valid_place(f.p, f.radius);
    check(f.slots >= 0 && f.radius > 0, "Invalid feeder");
    valid(f.stock);
  }
  for (const auto &b : bodies) {
    const auto p = b.p;
    check(p.x >= cfg.radius - tol && p.x <= cfg.width - cfg.radius + tol &&
              p.y >= cfg.radius - tol && p.y <= cfg.height - cfg.radius + tol,
          "Body outside arena");
    for (auto &wall : arena.walls)
      check(wall.from(p).length() >= cfg.radius - tol,
            "Body intersects a wall");
    check(b.capacity > 0 && std::isfinite(b.capacity) && b.intake_scale > 0 &&
              b.intake_scale <= 100 && b.crop.volume <= b.capacity + tol,
          "Invalid crop capacity");
    valid(b.crop);
    check(std::isfinite(b.angle) && b.speed >= 0 && std::isfinite(b.speed) &&
              b.motor >= 0 && b.motor <= cfg.max_speed + tol &&
              std::abs(b.yaw) <= cfg.max_yaw + tol && std::isfinite(b.intake) &&
              std::isfinite(b.exchange),
          "Invalid motion state");
  }
}

void World::find_pairs() {
  // Clear only occupied bins. All bodies are in canonical ID order.
  for (int cell : used_bins)
    bin_head[cell] = -1;
  used_bins.clear();
  pairs.clear();
  const int ny = int(bin_head.size()) / nx;
  for (int i = 0; i < int(bodies.size()); ++i) {
    const Point p = bodies[i].p;
    const int x = std::clamp(int(p.x / bin_width), 0, nx - 1),
              y = std::clamp(int(p.y / bin_width), 0, ny - 1);
    for (int row = std::max(y - 1, 0); row <= std::min(y + 1, ny - 1); ++row)
      for (int col = std::max(x - 1, 0); col <= std::min(x + 1, nx - 1); ++col)
        for (int j = bin_head[row * nx + col]; j >= 0; j = previous_bin[j])
          if ((p - bodies[j].p).norm2() <= bin_width * bin_width)
            pairs.push_back({j, i});
    const int cell = y * nx + x;
    previous_bin[i] = bin_head[cell];
    if (previous_bin[i] < 0)
      used_bins.push_back(cell);
    bin_head[cell] = i;
  }
}

const std::vector<Observation> &World::sense() {
  if (ready)
    return obs;
  find_pairs();
  for (int i = 0; i < int(bodies.size()); ++i) {
    const Body &b = bodies[i];
    Observation &o = obs[i];
    o.fill(0.);
    const Point f = heading(b.angle), side = f.left();
    for (int k = 0; k < 2; ++k) {
      const auto antenna =
          f * cfg.forward + side * (k == 0 ? cfg.lateral : -cfg.lateral);
      if (cfg.chemical && signal > 0) {
        const auto reach = 1 - arena.touch(b.p, antenna);
        const auto q = b.p + antenna * std::max(0., reach - 1e-7);
        o[TrailL + k] = surface.sample(arena, q, time);
      }
      o[WallL + k] = arena.touch(
          b.p, f * cfg.touch + side * (k == 0 ? cfg.lateral : -cfg.lateral));
      o[SideL + k] = arena.touch(b.p, side * (k == 0 ? cfg.flank : -cfg.flank));
    }
    double nearest = std::numeric_limits<double>::infinity();
    nearby[i] = -1;
    for (int j = 0; j < int(sources.size()); ++j) {
      const auto &s = sources[j];
      double d = (b.p - s.p).length();
      if (d < nearest && d <= cfg.radius + s.radius && s.stock.volume > 0 &&
          arena.clear(b.p, s.p)) {
        nearest = d;
        nearby[i] = j;
        o[Food] = 1;
        o[Taste] = s.stock.taste();
      }
    }
    o[Nest] = nest.radius > 0 &&
              (b.p - nest.p).length() <= cfg.radius + nest.radius &&
              arena.clear(b.p, nest.p);
    o[Stretch] = unit(b.crop.volume / b.capacity);
    o[SelfSpeed] = b.speed;
    o[SelfYaw] = b.yaw;
    o[Intake] = b.intake;
    o[Exchange] = b.exchange;
  }
  if (cfg.social) {
    for (auto [i, j] : pairs) {
      const auto v = bodies[j].p - bodies[i].p;
      const double d = v.length();
      if (d > cfg.contact || !arena.clear(bodies[i].p, bodies[j].p))
        continue;
      auto report = [&](int index, Point dir) {
        const auto f = heading(bodies[index].angle);
        const double side = clamp(dir.dot(f.left()) / d);
        const double gain = unit(0.5 + 0.5 * dir.dot(f) / d);
        auto &o = obs[index];
        o[PeerL] = std::max(o[PeerL], gain * (1 + side) * 0.5);
        o[PeerR] = std::max(o[PeerR], gain * (1 - side) * 0.5);
      };
      report(i, v);
      report(j, v * (-1));
    }
  }
  ready = true;
  return obs;
}

void World::step(const Action *commands, std::size_t count, bool record) {
  check(commands && count == bodies.size(),
        "One actuator vector per worker is required");
  check(time < (1ULL << 52), "Tick overflow");
  for (std::size_t i = 0; i < count; ++i)
    for (int j = 0; j < ActCount; ++j)
      check(commands[i][j] >= ((j == Turn) ? -1. : 0.) && commands[i][j] <= 1.,
            "Actuator command out of bounds");
  logging = record;
  log.clear();
  sense();
  for (int i = 0; i < int(count); ++i) {
    auto &b = bodies[i];
    outcomes[i] = {};
    const int current = nearby[i] < 0 ? -1 : sources[nearby[i]].id;
    if (current >= 0 && current != b.last_food)
      emit({Kind::Arrival, b.id, current, {}, 0, b.p, b.p});
    b.last_food = current;
  }
  // Inspect peer eligibility at the sensing boundary. Transact only after
  // measuring the duration of contact along the resolved motion.
  contacts.clear();
  if (cfg.social) {
    for (auto [i, j] : pairs) {
      const auto &a = bodies[i];
      const auto &b = bodies[j];
      if ((a.p - b.p).length() > cfg.contact || !arena.clear(a.p, b.p))
        continue;
      emit({Kind::Touch, a.id, b.id, {}, 0, a.p, b.p});
      if ((commands[i][Release] * commands[j][Accept] > 0 ||
           commands[j][Release] * commands[i][Accept] > 0))
        contacts.push_back(
            {-1, i, j, key(cfg.seed, time, a.id, 1000ULL + Tick(b.id))});
    }
  }
  move(commands);
  transact(commands);
  update_field(commands);
  ready = false;
  ++time;
  audit();
}

void World::audit(bool scan_field) const {
  auto total = nest.contents;
  valid(total);
  for (auto q : {budget.initial, budget.added, budget.consumed, budget.lost})
    valid(q);
  for (const auto &s : sources) {
    valid(s.stock);
    total.add(s.stock);
  }
  for (const auto &b : bodies) {
    valid(b.crop);
    check(b.crop.volume <= b.capacity + tol, "Crop overflow");
    total.add(b.crop);
  }
  check(nest.contents.volume <= nest.capacity + tol, "Store overflow");
  total.add(budget.consumed);
  total.add(budget.lost);
  equal(budget.initial.volume + budget.added.volume, total.volume);
  equal(budget.initial.sugar + budget.added.sugar, total.sugar);
  for (auto x : {signal, budget.initial_signal, budget.laid, budget.evaporated,
                 budget.removed})
    check(x >= 0 && std::isfinite(x), "Invalid signal balance");
  equal(budget.initial_signal + budget.laid,
        signal + budget.evaporated + budget.removed);
  if (scan_field)
    equal(signal, surface.sum(time));
}

Snapshot World::snapshot() const {
  return {time,   bodies,       sources,          nest,           budget,
          signal, cfg.chemical, surface.stored(), surface.times()};
}

void World::restore(const Snapshot &s) {
  check(s.tick < (1ULL << 52) && s.bodies.size() == bodies.size() &&
            s.sources.size() == sources.size(),
        "World checkpoint dimensions");
  for (std::size_t i = 0; i < bodies.size(); ++i)
    check(s.bodies[i].id == bodies[i].id, "Worker ID mismatch");
  for (std::size_t i = 0; i < sources.size(); ++i)
    check(s.sources[i].id == sources[i].id, "Source ID mismatch");
  auto trial = *this;
  trial.bodies = s.bodies;
  trial.sources = s.sources;
  trial.nest = s.nest;
  trial.budget = s.budget;
  trial.signal = s.signal;
  trial.time = s.tick;
  trial.cfg.chemical = s.chemical;
  trial.surface.restore(s.tick, s.masses, s.times);
  trial.validate_state();
  trial.find_pairs();
  for (auto [i, j] : trial.pairs)
    check((trial.bodies[i].p - trial.bodies[j].p).length() >=
              2 * cfg.radius - tol,
          "Overlapping bodies in checkpoint");
  trial.audit(true);
  trial.ready = false;
  trial.log.clear();
  trial.outcomes.assign(bodies.size(), {});
  *this = std::move(trial);
}
void World::clear() {
  log = {{Kind::Erase, -1, -1, {}, signal}};
  budget.removed += signal;
  surface.fill(0, time);
  signal = 0;
  ready = false;
}
void World::stroke(Point a, Point b, double amount) {
  // External strokes are rare. Stage them so invalid geometry is atomic.
  auto next = surface;
  next.stroke(arena, a, b, time, amount);
  surface = std::move(next);
  signal += amount;
  budget.laid += amount;
  log = {{Kind::Stroke, -1, -1, {}, amount, a, b}};
  ready = false;
}
void World::rotate(int id, double radians) {
  auto &b = find_id(bodies, id);
  check(std::isfinite(radians), "Invalid angular displacement");
  b.angle = std::remainder(b.angle + radians, 6.283185307179586);
  log = {{Kind::Turn, id, -1, {}, 0, b.p, b.p}};
  ready = false;
}
void World::chemistry(bool enabled) {
  cfg.chemical = enabled;
  log = {{Kind::Sense}};
  ready = false;
}
void World::supply(int id, Liquid q, bool replace) {
  valid(q);
  auto &f = find_id(sources, id);
  log.clear();
  if (replace) {
    budget.lost.add(f.stock);
    log.push_back({Kind::Discard, -1, id, f.stock, 0, f.p, f.p});
    f.stock = {};
  }
  f.stock.add(q);
  budget.added.add(q);
  log.push_back(
      {replace ? Kind::Replace : Kind::Source, -1, id, q, 0, f.p, f.p});
  ready = false;
  audit();
}
void World::consume(double volume) {
  const auto q = nest.contents.draw(volume);
  budget.consumed.add(q);
  log = {{Kind::Consume, -1, -1, q, 0, nest.p, nest.p}};
  ready = false;
  audit();
}
} // namespace colony::world
