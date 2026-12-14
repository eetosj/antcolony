#include "colony/world.hpp"
#include <mutex>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <tuple>

namespace py = pybind11;
namespace {
using namespace colony::world;
using namespace pybind11::literals;
template <class T>
void option(py::dict input, py::dict output, const char *name, T &target) {
  if (input.contains(name))
    target = py::cast<T>(input[name]);
  if constexpr (std::is_floating_point_v<T>)
    check(std::isfinite(target), "Nonfinite option");
  output[name] = target;
}
void known(py::dict input, py::dict keys) {
  for (auto item : input)
    if (!keys.contains(item.first))
      throw std::invalid_argument("Unknown parameter " +
                                  py::str(item.first).cast<std::string>());
}

py::dict settings(py::dict input, Config &c) {
  py::dict out;
#define FIELD(name) option(input, out, #name, c.name)
  FIELD(width);
  FIELD(height);
  FIELD(dt);
  FIELD(radius);
  FIELD(max_speed);
  FIELD(acceleration);
  FIELD(max_yaw);
  FIELD(forward);
  FIELD(lateral);
  FIELD(touch);
  FIELD(flank);
  FIELD(contact);
  FIELD(cell);
  FIELD(half_life);
  FIELD(diffusion);
  FIELD(mark_rate);
  FIELD(mark_mass);
  FIELD(marks_per_mm);
  FIELD(chemical);
  FIELD(social);
  FIELD(intake_rate);
  FIELD(transfer_rate);
  FIELD(store_rate);
  FIELD(seed);
#undef FIELD
  known(input, out);
  return out;
}
py::dict settings(py::dict input, Tuning &c) {
  py::dict out;
#define FIELD(name) option(input, out, #name, c.name)
  FIELD(cruise);
  FIELD(speed_sigma);
  FIELD(speed_tau);
  FIELD(noise);
  FIELD(burst);
  FIELD(noise_tau);
  FIELD(wall_gain);
  FIELD(adhesion);
  FIELD(edge_gain);
  FIELD(edge_tau);
  FIELD(peer_gain);
  FIELD(trail_gain);
  FIELD(threshold);
  FIELD(pause_rate);
  FIELD(pause_time);
  FIELD(reversal_rate);
  FIELD(mark_effort);
#undef FIELD
  known(input, out);
  check(c.cruise >= 0 && c.edge_tau > 0 && c.speed_tau > 0 && c.noise_tau > 0 &&
            c.speed_sigma >= 0 && c.noise >= 0 && c.threshold > 0 &&
            c.pause_rate >= 0 && c.pause_time >= 0 && c.reversal_rate >= 0 &&
            c.mark_effort >= 0 && c.mark_effort <= 1,
        "Invalid analytical policy settings");
  return out;
}
template <class T> T parse(py::dict input) {
  T result{};
  settings(input, result);
  return result;
}
int integer(double x) {
  check(x >= -1 && x <= 2147483647 && int(x) == x,
        "Invalid ID or integer parameter");
  return int(x);
}
using BodyInit = std::array<double, 11>;
using FoodInit = std::array<double, 8>;
using Home = std::array<double, 6>;
using Edge = std::array<double, 4>;
using Record = std::array<double, 11>;
using BodyState = std::array<double, 13>;
using PolicyState = std::array<double, 6>;
using LiquidPair = std::array<double, 2>;
using Row = std::array<double, 16 + SenseCount + ActCount>;
using Table = py::array_t<double, py::array::c_style>;
using FoodStocks = std::vector<LiquidPair>;
using Log = std::vector<Record>;

std::vector<Segment> walls(const std::vector<Edge> &input) {
  std::vector<Segment> result;
  for (auto [x, y, a, b] : input)
    result.push_back({{x, y}, {a, b}});
  return result;
}
std::vector<Body> bodies(const std::vector<BodyInit> &rows) {
  std::vector<Body> result;
  for (auto [id, x, y, angle, capacity, scale, volume, sugar, speed, yaw,
             reflection] : rows) {
    check(speed > 0 && speed < 100 && yaw > 0 && yaw < 100 &&
              std::abs(reflection) == 1,
          "Invalid worker variation");
    result.push_back(
        {integer(id), {x, y}, angle, capacity, scale, {volume, sugar}});
  }
  return result;
}
std::vector<Source> food(const std::vector<FoodInit> &rows) {
  std::vector<Source> result;
  for (auto [id, x, y, radius, slots, volume, sugar, refill] : rows) {
    check(refill == 0 || refill == 1, "Invalid refill flag");
    result.push_back({integer(id),
                      {x, y},
                      radius,
                      integer(slots),
                      {volume, sugar},
                      refill != 0});
  }
  return result;
}
Reservoir home(const Home &a) {
  return {{a[0], a[1]}, a[2], a[3], {a[4], a[5]}};
}
LiquidPair pair(Liquid q) { return {q.volume, q.sugar}; }
Liquid liquid(LiquidPair q) { return {q[0], q[1]}; }
BodyState state(const Body &b) {
  return {double(b.id),
          b.p.x,
          b.p.y,
          b.angle,
          b.crop.volume,
          b.crop.sugar,
          b.motor,
          b.speed,
          b.yaw,
          b.intake,
          b.exchange,
          double(b.feeding),
          double(b.last_food)};
}
void put_event(Log &output, Tick t, const Event &e) {
  output.push_back({double(t), double(e.type), double(e.worker),
                    double(e.other), e.amount.volume, e.amount.sugar, e.signal,
                    e.from.x, e.from.y, e.to.x, e.to.y});
}
template <class Data> Table table(const Data &rows) {
  constexpr auto cols = std::tuple_size_v<typename Data::value_type>;
  Table result({py::ssize_t(rows.size()), py::ssize_t(cols)});
  auto *dst = result.mutable_data();
  for (auto &row : rows)
    dst = std::copy(row.begin(), row.end(), dst);
  return result;
}
template <typename T>
py::array_t<T> plane(const Field &f, const std::vector<T> &data) {
  py::array_t<T> result({f.rows(), f.cols()});
  std::copy(data.begin(), data.end(), result.mutable_data());
  return result;
}
template <typename T> std::vector<T> grid(const Field &f, py::handle item) {
  using Arr = py::array_t<T, py::array::c_style>;
  check(Arr::check_(item), "Invalid checkpoint field dtype or stride");
  auto a = py::reinterpret_borrow<Arr>(item);
  check(a.ndim() == 2 && a.shape(0) == f.rows() && a.shape(1) == f.cols(),
        "Invalid checkpoint field dimensions");
  std::vector<T> result(a.size());
  std::memcpy(result.data(), a.data(), result.size() * sizeof(T));
  return result;
}
py::dict ledger(const World &world) {
  const auto &b = world.ledger();
  Liquid stock{}, carried{};
  for (auto &s : world.feeders())
    stock.add(s.stock);
  for (auto &w : world.workers())
    carried.add(w.crop);
  return py::dict("initial"_a = pair(b.initial), "added"_a = pair(b.added),
                  "consumed"_a = pair(b.consumed), "lost"_a = pair(b.lost),
                  "stored"_a = pair(world.store().contents),
                  "sources"_a = pair(stock), "crops"_a = pair(carried),
                  "signal"_a = world.total_signal(),
                  "background"_a = b.initial_signal, "deposited"_a = b.laid,
                  "evaporated"_a = b.evaporated, "erased"_a = b.removed);
}

class Population {
  World world;
  Tuning policy;
  std::vector<Memory> histories;
  std::vector<Action> actions;
  std::mutex access;
  auto lock() {
    std::unique_lock<std::mutex> guard(access, std::try_to_lock);
    if (!guard.owns_lock())
      throw std::runtime_error("World is advancing on another thread");
    return guard;
  }
  FoodStocks stocks() const {
    FoodStocks q;
    for (auto &f : world.feeders())
      q.push_back(pair(f.stock));
    return q;
  }
  void output(double *row, const std::vector<Observation> &observations) const {
    for (std::size_t i = 0; i < actions.size(); ++i) {
      const Body &b = world.workers()[i];
      const Outcome &z = world.results()[i];
      const std::array<double, 16> values{double(world.tick()),
                                          double(b.id),
                                          b.p.x,
                                          b.p.y,
                                          b.angle,
                                          b.speed,
                                          b.yaw,
                                          b.crop.volume,
                                          b.crop.sugar,
                                          b.intake,
                                          b.exchange,
                                          z.distance,
                                          z.deposit,
                                          double(z.wall),
                                          double(z.collision),
                                          double(z.waiting)};
      row = std::copy(values.begin(), values.end(), row);
      row = std::copy(observations[i].begin(), observations[i].end(), row);
      row = std::copy(actions[i].begin(), actions[i].end(), row);
    }
  }
  py::tuple run(int steps, int stride, bool record, bool baseline) {
    check(steps >= 1 && stride >= 0, "Invalid step count or sample spacing");
    auto n = actions.size();
    constexpr auto cols = std::tuple_size_v<Row>;
    const int frames = stride ? steps / stride : 0;
    check(frames * n <= 4000000, "Run in smaller chunks");
    Table data({py::ssize_t(frames), py::ssize_t(n), py::ssize_t(cols)});
    double *dst = data.mutable_data();
    const auto &c = world.config();
    Log events;
    {
      py::gil_scoped_release release;
      for (int k = 1; k <= steps; ++k) {
        // The observation buffer remains unchanged until the next sense().
        const auto &obs = world.sense();
        if (baseline)
          for (std::size_t i = 0; i < n; ++i)
            actions[i] = comparison(policy, histories[i], obs[i], c.dt,
                                    c.max_speed, c.max_yaw, c.seed,
                                    world.tick(), world.workers()[i].id);
        world.step(actions.data(), n, record);
        if (stride && k % stride == 0) {
          output(dst, obs);
          dst += n * cols;
        }
        if (record)
          for (const auto &e : world.events())
            put_event(events, world.tick(), e);
      }
    }
    return py::make_tuple(std::move(data), table(events));
  }

public:
  Population(py::dict config, py::dict tuning,
             const std::vector<Edge> &geometry, std::vector<BodyInit> workers,
             const std::vector<FoodInit> &sites, Home store, double background)
      : world(parse<Config>(config), walls(geometry), bodies(workers),
              food(sites), home(store), background),
        policy(parse<Tuning>(tuning)), histories(workers.size()),
        actions(workers.size()) {
    std::sort(workers.begin(), workers.end(),
              [](auto &a, auto &b) { return a[0] < b[0]; });
    for (std::size_t i = 0; i < workers.size(); ++i) {
      histories[i].speed_scale = workers[i][8];
      histories[i].turn_scale = workers[i][9];
      histories[i].reflection = integer(workers[i][10]);
    }
  }
  Tick ticks() {
    auto guard = lock();
    return world.tick();
  }
  Table observe() {
    auto guard = lock();
    return table(world.sense());
  }
  Table bodies_now() {
    auto guard = lock();
    std::vector<BodyState> data;
    for (auto &b : world.workers())
      data.push_back(state(b));
    return table(data);
  }
  py::tuple batch(int steps, int stride, bool events) {
    auto guard = lock();
    return run(steps, stride, events, true);
  }
  py::tuple step(const Table &u, bool sample, bool events) {
    auto guard = lock();
    check(u.ndim() == 2 && u.shape(0) == py::ssize_t(actions.size()) &&
              u.shape(1) == ActCount,
          "Invalid action shape");
    for (std::size_t i = 0; i < actions.size(); ++i)
      std::memcpy(actions[i].data(), u.data(i, 0), sizeof(double) * ActCount);
    return run(1, sample ? 1 : 0, events, false);
  }
  py::dict balance(bool verify) {
    auto guard = lock();
    world.audit(verify);
    auto result = ledger(world);
    result["stocks"] = stocks();
    return result;
  }
  double sample(double x, double y) {
    auto guard = lock();
    return world.sample({x, y});
  }
  Table surface() {
    auto guard = lock();
    const auto &f = world.field();
    auto dx = world.config().cell;
    Table result({f.rows(), f.cols()});
    auto *out = result.mutable_data();
    for (int k = 0; k < f.rows() * f.cols(); ++k)
      out[k] = f.value(k, world.tick()) / (dx * dx);
    return result;
  }
  Table intervene(std::string kind, int id, const std::array<double, 5> &p) {
    auto guard = lock();
    for (double value : p)
      check(std::isfinite(value), "Nonfinite intervention");
    if (kind == "stroke")
      world.stroke({p[0], p[1]}, {p[2], p[3]}, p[4]);
    else if (kind == "clear")
      world.clear();
    else if (kind == "rotate")
      world.rotate(id, p[0]);
    else if (kind == "chemical")
      world.chemistry(p[0] != 0);
    else if (kind == "consume")
      world.consume(p[0]);
    else if (kind == "refill" || kind == "replace")
      world.supply(id, {p[0], p[1]}, kind == "replace");
    else
      throw std::invalid_argument("Unknown world intervention");
    Log events;
    for (auto &e : world.events())
      put_event(events, world.tick(), e);
    return table(events);
  }

  py::dict save() {
    auto guard = lock();
    world.audit(true);
    std::vector<BodyState> data;
    for (const auto &b : world.workers())
      data.push_back(state(b));
    std::vector<PolicyState> memory;
    for (const auto &m : histories)
      memory.push_back(
          {m.forward_noise, m.turn_noise, m.rest, m.pivot, m.left, m.right});
    const auto &f = world.field();
    return py::dict("tick"_a = world.tick(), "bodies"_a = data,
                    "stocks"_a = stocks(), "ledger"_a = ledger(world),
                    "chemical"_a = world.config().chemical,
                    "history"_a = memory, "mass"_a = plane(f, f.stored()),
                    "times"_a = plane(f, f.times()));
  }
  void load(const py::dict &d) {
    auto guard = lock();
    Snapshot s = world.snapshot();
    s.tick = py::cast<Tick>(d["tick"]);
    s.chemical = py::cast<bool>(d["chemical"]);
    auto rows = py::cast<std::vector<BodyState>>(d["bodies"]);
    auto supplies = py::cast<FoodStocks>(d["stocks"]);
    auto memory = py::cast<std::vector<PolicyState>>(d["history"]);
    check(rows.size() == s.bodies.size() &&
              supplies.size() == s.sources.size() &&
              memory.size() == histories.size(),
          "Checkpoint row counts");
    auto next = histories;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      auto &b = s.bodies[i];
      auto [id, x, y, angle, v, q, motor, speed, yaw, in, out, feeding,
            arrival] = rows[i];
      b.id = integer(id);
      b.p = {x, y};
      b.angle = angle;
      b.crop = {v, q};
      b.motor = motor;
      b.speed = speed;
      b.yaw = yaw;
      b.intake = in;
      b.exchange = out;
      b.feeding = integer(feeding);
      b.last_food = integer(arrival);
      for (double f : memory[i])
        check(std::isfinite(f), "Invalid policy state");
      auto &m = next[i];
      m.left = memory[i][4];
      m.right = memory[i][5];
      std::tie(m.forward_noise, m.turn_noise, m.rest, m.pivot) =
          std::make_tuple(memory[i][0], memory[i][1], memory[i][2],
                          memory[i][3]);
    }
    for (std::size_t i = 0; i < supplies.size(); ++i)
      s.sources[i].stock = liquid(supplies[i]);
    const auto l = py::cast<py::dict>(d["ledger"]);
    auto q = [&](const char *name) {
      return liquid(py::cast<LiquidPair>(l[name]));
    };
    s.nest.contents = q("stored");
    s.budget = {q("initial"),
                q("added"),
                q("consumed"),
                q("lost"),
                py::cast<double>(l["background"]),
                py::cast<double>(l["deposited"]),
                py::cast<double>(l["evaporated"]),
                py::cast<double>(l["erased"])};
    s.signal = py::cast<double>(l["signal"]);
    s.masses = grid<double>(world.field(), d["mass"]);
    s.times = grid<Tick>(world.field(), d["times"]);
    world.restore(s);
    histories = std::move(next);
  }
};
} // namespace

void bind_world(py::module_ &m) {
  m.def("world_defaults", []() {
    Config c;
    Tuning t;
    return py::make_tuple(settings({}, c), settings({}, t));
  });
  py::class_<Population>(m, "World")
      .def(py::init<py::dict, py::dict, const std::vector<Edge> &,
                    std::vector<BodyInit>, const std::vector<FoodInit> &, Home,
                    double>())
      .def_property_readonly("ticks", &Population::ticks)
      .def("state", &Population::bodies_now)
      .def("observe", &Population::observe)
      .def("step", &Population::step, "actions"_a.noconvert(),
           "sample"_a = true, "events"_a = true)
      .def("comparison", &Population::batch, "steps"_a, "stride"_a = 1,
           "events"_a = true)
      .def("ledger", &Population::balance, "verify"_a = true)
      .def("concentration", &Population::sample)
      .def("field", &Population::surface)
      .def("intervene", &Population::intervene)
      .def("snapshot", &Population::save)
      .def("restore", &Population::load);
}
