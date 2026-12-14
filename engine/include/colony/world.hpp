#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace colony::world {
using Tick = std::uint64_t;
struct Point {
  double x = 0, y = 0;
  Point operator+(Point q) const { return {x + q.x, y + q.y}; }
  Point operator-(Point q) const { return {x - q.x, y - q.y}; }
  Point operator*(double k) const { return {x * k, y * k}; }
  Point left() const { return {-y, x}; }
  double dot(Point q) const { return x * q.x + y * q.y; }
  double norm2() const { return dot(*this); }
  double length() const { return std::sqrt(norm2()); }
};
inline Point heading(double angle) {
  return {std::cos(angle), std::sin(angle)};
}
inline double clamp(double x, double limit = 1.0) {
  return std::clamp(x, -limit, limit);
}
inline double unit(double x) { return std::clamp(x, 0., 1.); }
inline void check(bool valid, const char *why) {
  if (!valid)
    throw std::invalid_argument(why);
}

struct Segment {
  Point a, b;
  Point from(Point p) const;
  bool blocks(Point p, Point q) const;
  double ray(Point p, Point delta) const;
};

struct Liquid {
  double volume = 0, sugar = 0; // microlitres and micromoles of sucrose
  double taste() const { return volume > 0 ? sugar / volume : 0; }
  void add(Liquid q) {
    volume += q.volume;
    sugar += q.sugar;
  }
  Liquid draw(double amount);
};
struct Source {
  int id;
  Point p;
  double radius;
  int slots;
  Liquid stock;
  bool refill;
};
struct Reservoir {
  Point p;
  double radius = 0, capacity = 0;
  Liquid contents;
};
struct Budget {
  Liquid initial, added, consumed, lost;
  double initial_signal = 0, laid = 0, evaporated = 0, removed = 0;
};
struct Body {
  int id;
  Point p;
  double angle = 0, capacity = 0.3, intake_scale = 1;
  Liquid crop;
  double motor = 0, speed = 0, yaw = 0, intake = 0, exchange = 0;
  int feeding = -1, last_food = -1;
};
struct Config {
  double width = 120, height = 80, dt = 0.01;
  double radius = 0.65, max_speed = 42, acceleration = 180, max_yaw = 9;
  double forward = 2.2, lateral = 1.1, touch = 2.6, contact = 1.65, flank = 2.8;
  double cell = 1, half_life = 1800, diffusion = 0;
  double mark_rate = 8, mark_mass = 1;
  bool marks_per_mm = false, chemical = true, social = true;
  double intake_rate = 0.3 / 72, transfer_rate = 0.03, store_rate = 0.05;
  Tick seed = 1;
};
struct Arena {
  double width, height;
  std::vector<Segment> walls;
  explicit Arena(const Config &cfg, std::vector<Segment> walls);
  bool inside(Point p) const;
  bool clear(Point p, Point q) const;
  double touch(Point p, Point reach) const;
};
class Field {
  double dx, dt, half_life, diffusivity;
  std::vector<double> mass, scratch;
  std::vector<Tick> last;
  std::vector<unsigned char> links;
  int nx, ny;
  Point center(int i, int j) const { return {(i + 0.5) * dx, (j + 0.5) * dx}; }
  template <class Fn> bool footprint(const Arena &, Point, Fn) const;

public:
  Field(const Config &cfg, const Arena &a);
  int cols() const { return nx; }
  int rows() const { return ny; }
  const std::vector<double> &stored() const { return mass; }
  const std::vector<Tick> &times() const { return last; }
  double value(int index, Tick t) const;
  double sample(const Arena &, Point, Tick) const;
  void evolve(Tick t);
  void deposit(const Arena &, Point, Tick, double);
  void stroke(const Arena &, Point, Point, Tick, double);
  void fill(double concentration, Tick t);
  double sum(Tick t) const;
  void restore(Tick clock, std::vector<double> values,
               std::vector<Tick> timestamps);
};

// Neither controller receives a pose, a worker ID from another body, a source
// ID or a reference to the arena. All distances in observations are egocentric.
enum Sense {
  TrailL,
  TrailR,
  WallL,
  WallR,
  SideL,
  SideR,
  PeerL,
  PeerR,
  Food,
  Taste,
  Nest,
  Stretch,
  SelfSpeed,
  SelfYaw,
  Intake,
  Exchange,
  SenseCount
};
enum Act { Thrust, Turn, Drink, Release, Accept, Mark, ActCount };
using Observation = std::array<double, SenseCount>;
using Action = std::array<double, ActCount>;
struct Tuning {
  double cruise = 19, speed_sigma = 0.34, speed_tau = 0.65;
  double noise = 1.86, noise_tau = 0.18, wall_gain = 6, peer_gain = 2;
  double trail_gain = 12, threshold = 0.1, pause_rate = 0.10, pause_time = 0.35;
  double reversal_rate = 0.035, mark_effort = 0.55;
  double edge_gain = 0, edge_tau = .18, adhesion = 0, burst = 0;
};
struct Memory {
  double forward_noise = 0, turn_noise = 0, rest = 0, pivot = 0;
  double speed_scale = 1, turn_scale = 1;
  double left = 0, right = 0;
  int reflection = 1;
};
Tick key(Tick seed, Tick tick, int id, Tick channel);
double uniform(Tick seed, Tick tick, int id, Tick channel);
Action comparison(const Tuning &, Memory &, const Observation &, double dt,
                  double max_speed, double max_yaw, Tick seed, Tick tick,
                  int id);

enum class Kind {
  Touch,
  Wall,
  Arrival,
  Drink,
  Queue,
  Transfer,
  Store,
  Refill,
  Deposit,
  Consume,
  Replace,
  Discard,
  Erase,
  Stroke,
  Turn,
  Sense,
  Source
};
struct Event {
  Kind type;
  int worker = -1, other = -1;
  Liquid amount{};
  double signal = 0;
  Point from{}, to{};
};
struct Outcome {
  double distance = 0, deposit = 0;
  bool wall = false, collision = false, waiting = false;
};
struct Snapshot {
  Tick tick;
  std::vector<Body> bodies;
  std::vector<Source> sources;
  Reservoir nest;
  Budget budget;
  double signal;
  bool chemical;
  std::vector<double> masses;
  std::vector<Tick> times;
};
class World {
  struct Pair {
    int i, j;
  };
  struct Plane {
    int i, j;
    Point normal;
    double slack;
  };
  struct Bound {
    Point normal;
    double slack;
    int next;
  };
  struct Request {
    int source, i, j;
    Tick priority;
  };
  Config cfg;
  Arena arena;
  Field surface;
  std::vector<Body> bodies;
  std::vector<Source> sources;
  Reservoir nest;
  Budget budget;
  Tick time = 0;
  double signal = 0;
  int substeps;
  bool ready = false, logging = true;
  std::vector<Observation> obs;
  std::vector<Outcome> outcomes;
  std::vector<Event> log;
  std::vector<int> nearby, previous_bin, bin_head, used_bins;
  std::vector<Pair> pairs;
  std::vector<Plane> planes;
  std::vector<Bound> bounds;
  std::vector<Point> delta, correction, path;
  std::vector<double> meal_time, nest_time, final_speed;
  std::vector<int> affected;
  std::vector<Request> claims, contacts;
  std::vector<bool> taken;
  std::vector<int> holders;
  int nx;
  double bin_width;
  void find_pairs();
  void move(const Action *commands);
  void resolve();
  Point slide(int i, double limit) const;
  void transact(const Action *commands);
  void update_field(const Action *commands);
  void emit(Event e) {
    if (logging)
      log.push_back(e);
  }
  void validate_state() const;

public:
  World(Config cfg, std::vector<Segment> walls, std::vector<Body> population,
        std::vector<Source> sources = {}, Reservoir nest = {},
        double background = 0);
  const Config &config() const { return cfg; }
  const std::vector<Body> &workers() const { return bodies; }
  const std::vector<Source> &feeders() const { return sources; }
  const Reservoir &store() const { return nest; }
  const Field &field() const { return surface; }
  const Budget &ledger() const { return budget; }
  const std::vector<Event> &events() const { return log; }
  const std::vector<Outcome> &results() const { return outcomes; }
  double total_signal() const { return signal; }
  Tick tick() const { return time; }
  double sample(Point p) const { return surface.sample(arena, p, time); }
  const std::vector<Observation> &sense();
  void step(const Action *commands, std::size_t count, bool record = true);
  void audit(bool scan_field = false) const;
  Snapshot snapshot() const;
  void restore(const Snapshot &snapshot);
  void stroke(Point a, Point b, double mass);
  void clear();
  void rotate(int worker, double radians);
  void chemistry(bool enabled);
  void supply(int source, Liquid amount, bool replace);
  void consume(double volume);
};
} // namespace colony::world
