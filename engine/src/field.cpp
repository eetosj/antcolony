#include "colony/world.hpp"

#include <limits>
#include <numeric>
#include <utility>

namespace colony::world {
namespace {
double cross(Point u, Point v) { return u.x * v.y - u.y * v.x; }
constexpr double epsilon = 1e-10;
int cells(double length, double dx) {
  const double n = length / dx;
  check(std::isfinite(n) && n >= 1 && n <= 100000 &&
            std::abs(n - std::round(n)) < 1e-8,
        "Grid spacing must divide the arena exactly");
  return int(std::round(n));
}
} // namespace

Point Segment::from(Point p) const {
  const Point along = b - a;
  return (p - a) - along * unit((p - a).dot(along) / along.norm2());
}

double Segment::ray(Point p, Point d) const {
  const Point edge = b - a, offset = a - p;
  const double det = cross(d, edge);
  if (std::abs(det) < epsilon) {
    if (std::abs(cross(offset, d)) > epsilon)
      return 1;
    const auto len = d.norm2();
    if (len < epsilon * epsilon)
      return from(p).norm2() < epsilon * epsilon ? 0 : 1;
    auto lo = offset.dot(d), hi = (b - p).dot(d);
    if (lo > hi)
      std::swap(lo, hi);
    return hi < 0 ? 1 : unit(lo / len);
  }
  const double t = cross(offset, edge) / det, u = cross(offset, d) / det;
  if (u < -epsilon || u > 1 + epsilon || t < -epsilon || t > 1 + epsilon)
    return 1;
  return unit(t);
}
bool Segment::blocks(Point p, Point q) const {
  // A grid centre lying on a wall cannot be shared by either side.
  if (std::max(p.x, q.x) < std::min(a.x, b.x) - epsilon ||
      std::min(p.x, q.x) > std::max(a.x, b.x) + epsilon ||
      std::max(p.y, q.y) < std::min(a.y, b.y) - epsilon ||
      std::min(p.y, q.y) > std::max(a.y, b.y) + epsilon)
    return false;
  return ray(p, q - p) < 1 || from(q).norm2() < epsilon * epsilon;
}

Arena::Arena(const Config &cfg, std::vector<Segment> edges)
    : width(cfg.width), height(cfg.height), walls(std::move(edges)) {
  check(width > 0 && height > 0 && width <= 100000 && height <= 100000,
        "Invalid arena extent");
  for (auto &wall : walls)
    check(inside(wall.a) && inside(wall.b) && (wall.a - wall.b).length() > 1e-8,
          "Walls must be nonempty segments in the arena");
}
bool Arena::inside(Point p) const {
  return p.x >= 0 && p.x <= width && p.y >= 0 && p.y <= height;
}
bool Arena::clear(Point p, Point q) const {
  if (!inside(p) || !inside(q))
    return false;
  for (const auto &wall : walls)
    if (wall.blocks(p, q))
      return false;
  return true;
}
double Arena::touch(Point p, Point d) const {
  double t = 1;
  if (d.x > 0)
    t = std::min(t, (width - p.x) / d.x);
  if (d.x < 0)
    t = std::min(t, -p.x / d.x);
  if (d.y > 0)
    t = std::min(t, (height - p.y) / d.y);
  if (d.y < 0)
    t = std::min(t, -p.y / d.y);
  for (auto &wall : walls)
    t = std::min(t, wall.ray(p, d));
  return unit(1 - t);
}

Field::Field(const Config &cfg, const Arena &a)
    : dx(cfg.cell), dt(cfg.dt), half_life(cfg.half_life),
      diffusivity(cfg.diffusion), nx(cells(a.width, dx)),
      ny(cells(a.height, dx)) {
  check(dt > 0 && dt <= 1 && dx >= 0.05 && std::isfinite(dx) &&
            half_life >= 0 && std::isfinite(half_life) && diffusivity >= 0 &&
            diffusivity * dt / (dx * dx) <= 250,
        "Invalid field settings");
  check(1LL * nx * ny <= 16000000, "Field exceeds cell budget");
  mass.resize(nx * ny);
  last.resize(mass.size());
  if (diffusivity > 0)
    scratch.resize(mass.size());
  if (!a.walls.empty() || diffusivity > 0) {
    links.resize(mass.size());
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        Point p = center(i, j);
        auto &mask = links[j * nx + i];
        if (!a.clear(p, p))
          continue;
        mask = 4;
        if (diffusivity > 0) {
          if (i + 1 < nx && a.clear(p, center(i + 1, j)))
            mask |= 1;
          if (j + 1 < ny && a.clear(p, center(i, j + 1)))
            mask |= 2;
        }
      }
  }
}

double Field::value(int k, Tick t) const {
  if (mass[k] == 0 || half_life == 0 || last[k] == t)
    return mass[k];
  return mass[k] * std::exp2(-double(t - last[k]) * dt / half_life);
}

template <class Fn>
bool Field::footprint(const Arena &a, Point p, Fn apply) const {
  if (!a.inside(p))
    return false;
  const double x = p.x / dx - 0.5, y = p.y / dx - 0.5;
  const int left = int(std::floor(x)), bottom = int(std::floor(y));
  double total = 0;
  std::array<int, 4> ix;
  std::array<double, 4> weights;
  int count = 0;
  for (int j = bottom; j <= bottom + 1; ++j)
    for (int i = left; i <= left + 1; ++i) {
      if (i < 0 || i >= nx || j < 0 || j >= ny)
        continue;
      double w = (1 - std::abs(i - x)) * (1 - std::abs(j - y));
      if (w <= 0 || !a.clear(p, center(i, j)))
        continue;
      ix[count] = j * nx + i;
      weights[count++] = w;
      total += w;
    }
  if (total > 0) {
    for (int k = 0; k < count; ++k)
      apply(ix[k], weights[k] / total);
    return true;
  }
  // At a narrow corner all four interpolation centres may be occluded.
  // Choose only a visible centre on the same side. Reject unresolved deposits.
  double best = std::numeric_limits<double>::infinity();
  int nearest = -1;
  for (int j = std::max(0, bottom - 2); j <= std::min(ny - 1, bottom + 3); ++j)
    for (int i = std::max(0, left - 2); i <= std::min(nx - 1, left + 3); ++i) {
      const Point q = center(i, j);
      const double d = (p - q).norm2();
      if (d < best && a.clear(p, q)) {
        nearest = j * nx + i;
        best = d;
      }
    }
  if (nearest >= 0)
    apply(nearest, 1.);
  return nearest >= 0;
}
double Field::sample(const Arena &a, Point p, Tick t) const {
  double result = 0;
  footprint(a, p, [&](int k, double w) { result += w * value(k, t); });
  return result / (dx * dx);
}
void Field::deposit(const Arena &a, Point p, Tick t, double amount) {
  check(std::isfinite(amount) && amount >= 0, "Invalid mark mass");
  const bool ok = footprint(a, p, [&](int k, double w) {
    mass[k] = value(k, t) + amount * w;
    last[k] = t;
  });
  check(ok, "A mark has no visible surface cell. Refine the grid.");
}
void Field::stroke(const Arena &a, Point p, Point q, Tick t, double amount) {
  check(a.clear(p, q), "Stroke leaves the arena or crosses a wall");
  check(std::isfinite(amount) && amount >= 0, "Invalid stroke mass");
  int count = std::max(1, int(std::ceil((q - p).length() * 4 / dx)));
  for (int i = 0; i < count; ++i)
    deposit(a, p + (q - p) * ((i + 0.5) / count), t, amount / count);
}
void Field::fill(double concentration, Tick t) {
  check(concentration >= 0 && std::isfinite(concentration),
        "Invalid background signal");
  for (std::size_t k = 0; k < mass.size(); ++k)
    mass[k] = links.empty() || (links[k] & 4) ? concentration * dx * dx : 0.;
  std::fill(last.begin(), last.end(), t);
}
void Field::evolve(Tick t) {
  // With D=0 a timestamp is enough. Never visit untouched cells on this path.
  if (diffusivity == 0)
    return;
  for (int k = 0; k < nx * ny; ++k) {
    mass[k] = value(k, t);
    last[k] = t;
  }
  const double r = diffusivity * dt / (dx * dx);
  const int substeps = std::max(1, int(std::ceil(4 * r)));
  const double alpha = r / substeps;
  for (int step = 0; step < substeps; ++step) {
    for (int k = 0; k < nx * ny; ++k) {
      double neighbors = 0;
      int count = 0;
      if (links[k] & 1) {
        neighbors += mass[k + 1];
        ++count;
      }
      if (links[k] & 2) {
        neighbors += mass[k + nx];
        ++count;
      }
      if (k > 0 && (links[k - 1] & 1)) {
        neighbors += mass[k - 1];
        ++count;
      }
      if (k >= nx && (links[k - nx] & 2)) {
        neighbors += mass[k - nx];
        ++count;
      }
      scratch[k] = (1 - count * alpha) * mass[k] + alpha * neighbors;
    }
    mass.swap(scratch);
  }
}
double Field::sum(Tick t) const {
  long double total = 0;
  for (int k = 0; k < nx * ny; ++k)
    total += value(k, t);
  return double(total);
}
void Field::restore(Tick clock, std::vector<double> values,
                    std::vector<Tick> timestamps) {
  check(values.size() == mass.size() && timestamps.size() == last.size(),
        "Grid checkpoint shape");
  for (std::size_t i = 0; i < values.size(); ++i)
    check(std::isfinite(values[i]) && values[i] >= 0 &&
              timestamps[i] <= clock &&
              (links.empty() || (links[i] & 4) || values[i] == 0),
          "Invalid field checkpoint");
  mass = std::move(values);
  last = std::move(timestamps);
}
} // namespace colony::world
