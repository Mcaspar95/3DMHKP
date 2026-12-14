// Native bound construction and exact certification. No Python algorithm
// callbacks. GMP is used before normalization; HiGHS is a numerical
// candidate/optimization engine.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <gmpxx.h>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
using I = int64_t;
using V = std::vector<I>;
using D = std::vector<double>;
using B = mpz_class;
using Q = mpq_class;
using Groups = std::vector<std::vector<int>>;
using Shape = std::array<I, 3>;
struct Item {
  Shape d;
  double p;
};
struct Row {
  V w;
  I b = 0;
  std::string label;
};
using Pool = std::vector<Row>;
using Pools = std::array<Pool, 3>;
static double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
struct ProfileEntry {
  double seconds = 0;
  size_t calls = 0;
};
static thread_local bool profiling = false;
static thread_local std::map<std::string, ProfileEntry> profile_data;
struct Timer {
  std::string name;
  double start;
  bool active;
  explicit Timer(std::string n)
      : name(std::move(n)), start(profiling ? now() : 0), active(profiling) {}
  void stop() {
    if (active) {
      auto &v = profile_data[name];
      v.seconds += now() - start;
      v.calls++;
      active = false;
    }
  }
  ~Timer() { stop(); }
};
struct SolveRecord {
  size_t rows, solver_rows;
  int columns;
  bool integer;
  double seconds;
  int status, iterations;
};
static thread_local std::vector<SolveRecord> solve_records;
static void require(bool b, const char *s) {
  if (!b)
    throw std::invalid_argument(s);
}
static B big(I v) { return B((long)v); }
static Q rat(I v) { return Q((long)v); }
static I small(const B &v, I limit = (I(1) << 53)) {
  require(v >= 0 && v < big(limit),
          "Exact coefficient outside supported range");
  return v.get_si();
}
static py::int_ pybig(const B &v) {
  return py::reinterpret_steal<py::int_>(
      PyLong_FromString(const_cast<char *>(v.get_str().c_str()), nullptr, 10));
}
static py::list pairq(const Q &q) {
  py::list a;
  a.append(pybig(q.get_num()));
  a.append(pybig(q.get_den()));
  return a;
}
static Q rational(const B &num, const B &den) {
  require(den > 0, "Nonpositive rational denominator");
  Q q(num, den);
  q.canonicalize();
  return q;
}
static Q fraction(double x) {
  require(std::isfinite(x), "Nonfinite rational input");
  return Q(x);
}
static Row norm(const std::vector<B> &w, B b, std::string label = "") {
  if (b <= 0)
    return {};
  B g = b;
  for (auto &v : w) {
    require(v >= 0, "Negative coefficient");
    mpz_gcd(g.get_mpz_t(), g.get_mpz_t(), v.get_mpz_t());
  }
  Row r;
  r.b = small(B(b / g));
  r.label = label;
  B sum = 0;
  for (auto &v : w) {
    r.w.push_back(small(B(v / g)));
    sum += v / g;
  }
  require(sum < (B(1) << 60), "Row activity too large");
  return r;
}
static Row norm(V w, I b, std::string label = "") {
  if (b <= 0)
    return {};
  I g = b;
  for (I x : w) {
    require(x >= 0, "Negative coefficient");
    g = std::gcd(g, x);
  }
  b /= g;
  require(b < (I(1) << 53), "Capacity outside supported range");
  __int128 sum = 0;
  for (I &x : w) {
    x /= g;
    require(x < (I(1) << 53), "Coefficient outside supported range");
    sum += x;
  }
  require(sum < (I(1) << 60), "Row activity too large");
  return {std::move(w), b, label};
}
static bool dominates(const Row &a, const Row &b) {
  for (size_t j = 0; j < a.w.size(); j++)
    if (__int128(a.w[j]) * b.b < __int128(b.w[j]) * a.b)
      return false;
  return true;
}
static Pool frontier(const Pool &raw) {
  Pool out;
  for (auto &r : raw) {
    if (!r.b)
      continue;
    Row v = norm(r.w, r.b, r.label);
    if (!std::any_of(v.w.begin(), v.w.end(), [](I x) { return x; }))
      continue;
    bool dom = false;
    for (auto &u : out)
      if (dominates(u, v)) {
        dom = true;
        break;
      }
    if (dom)
      continue;
    out.erase(std::remove_if(out.begin(), out.end(),
                             [&](const Row &u) { return dominates(v, u); }),
              out.end());
    out.push_back(v);
  }
  return out;
}
static std::vector<I> breaks(I C, const V &s) {
  std::set<I> q = {0, C};
  for (I x : s)
    for (I t : {2 * x + 1, 2 * (C - x) + 1})
      if (t >= 0 && t <= C)
        q.insert(t);
  return {q.begin(), q.end()};
}
static Pool rawmaps(I C, const V &s, const std::string &family) {
  require(C > 0 && C <= 1000000, "Invalid map capacity");
  for (I x : s)
    require(x > 0 && x <= C, "Invalid axis length");
  Pool out;
  for (I q : breaks(C, s)) {
    V w;
    for (I x : s)
      w.push_back(2 * x < q ? 0 : 2 * x > 2 * C - q ? C : x);
    out.push_back({w, C, "threshold:" + std::to_string(q)});
  }
  if (family == "floor" || family == "rounding")
    for (I k = 1; k <= C; k++) {
      I K = C / k;
      V f, r;
      for (I x : s) {
        f.push_back(x / k);
        r.push_back(2 * x > C    ? 2 * (K - (C - x) / k)
                    : 2 * x == C ? K
                                 : 2 * (x / k));
      }
      out.push_back({f, K, "floor:" + std::to_string(k)});
      if (family == "rounding")
        out.push_back({r, 2 * K, "rounding:" + std::to_string(k)});
    }
  return out;
}
static I tighten(I C, const V &s, const V &w) {
  require(C > 0 && C <= 1000000, "Axis capacity outside supported range");
  V dp(C + 1);
  for (I c = 1; c <= C; c++) {
    dp[c] = dp[c - 1];
    for (size_t j = 0; j < s.size(); j++)
      if (s[j] <= c) {
        require(s[j] > 0, "Nonpositive length");
        __int128 v = __int128(dp[c - s[j]]) + w[j];
        require(v < (I(1) << 60), "DP activity too large");
        dp[c] = std::max(dp[c], I(v));
      }
  }
  return dp[C];
}
static Pool axis(I C, const V &s, const std::string &family, bool data) {
  V uniq = s;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  auto maps = frontier(rawmaps(C, uniq, family));
  if (data) {
    for (auto &m : maps) {
      I b = tighten(C, uniq, m.w);
      require(b > 0 && b <= m.b, "Invalid tightened scale");
      m.b = b;
    }
    maps = frontier(maps);
  }
  for (auto &m : maps) {
    V w;
    for (I x : s)
      w.push_back(
          m.w[std::lower_bound(uniq.begin(), uniq.end(), x) - uniq.begin()]);
    m.w = w;
  }
  return maps;
}
static Pool thresholds(I C, const V &s) {
  Pool out;
  std::set<V> seen;
  for (I q : breaks(C, s)) {
    V w;
    for (I x : s)
      w.push_back(2 * x < q ? 0 : 2 * x > 2 * C - q ? C : x);
    if (seen.insert(w).second)
      out.push_back({w, C, ""});
  }
  Pool keep;
  for (size_t k = 0; k < out.size(); k++) {
    bool dom = false;
    for (size_t j = 0; j < out.size(); j++)
      if (j != k && dominates(out[j], out[k])) {
        dom = true;
        break;
      }
    if (!dom)
      keep.push_back(out[k]);
  }
  return keep;
}
struct DP {
  V values;
  std::vector<int> pattern;
};
static DP group_dp(I C, const V &s, const V &w, const Groups &groups,
                   int exclude = -1, bool witness = false) {
  require(C > 0 && C <= 1000000 && s.size() == w.size(),
          "Invalid DP dimensions");
  B sum = 0;
  for (auto &g : groups) {
    I mx = 0;
    for (int j : g) {
      require(j >= 0 && size_t(j) < s.size(), "Bad group index");
      require(w[j] >= 0 && w[j] < (I(1) << 53), "Bad DP coefficient");
      require(s[j] > 0 && s[j] <= C, "Unfiltered axis length");
      mx = std::max(mx, w[j]);
    }
    sum += big(mx);
  }
  require(sum < (B(1) << 60), "Axis DP activity too large");
  V dp(C + 1);
  std::vector<std::vector<int>> parents;
  for (size_t i = 0; i < groups.size(); i++) {
    if (int(i) == exclude)
      continue;
    V next = dp;
    std::vector<int> pick;
    if (witness)
      pick.assign(C + 1, -1);
    std::vector<int> options;
    for (int j : groups[i]) {
      auto it = std::find_if(options.begin(), options.end(),
                             [&](int k) { return s[k] == s[j]; });
      if (it == options.end())
        options.push_back(j);
      else if (w[j] > w[*it])
        *it = j;
    }
    for (int j : options)
      for (I c = s[j]; c <= C; c++) {
        I v = dp[c - s[j]] + w[j];
        if (v > next[c]) {
          next[c] = v;
          if (witness)
            pick[c] = j;
        }
      }
    dp.swap(next);
    if (witness)
      parents.push_back(std::move(pick));
  }
  DP result{dp, {}};
  I c = C;
  if (witness)
    for (auto it = parents.rbegin(); it != parents.rend(); ++it) {
      int j = (*it)[c];
      if (j >= 0) {
        result.pattern.push_back(j);
        c -= s[j];
      }
    }
  return result;
}
static Row fs(I C, const V &s, int k) {
  require(C > 0 && C < (I(1) << 53) && k >= 0 && k <= 1000000,
          "Invalid FS capacity or parameter");
  for (I x : s)
    require(x >= 0 && x <= C, "Invalid FS length");
  if (k == 0)
    return norm(s, C, "identity");
  std::vector<B> w;
  for (I x : s) {
    B t = big(x) * (k + 1);
    w.push_back(t % big(C) == 0 ? B(big(x) * k) : B((t / big(C)) * big(C)));
  }
  return norm(w, big(C) * k, "FS04:" + std::to_string(k));
}
static Row lift(I C, const V &s, Row seed, const Groups &g,
                const std::vector<int> &order, const std::string &label) {
  I cap = group_dp(C, s, seed.w, g).values[C];
  if (!cap)
    return {};
  require(cap <= seed.b, "Invalid lifting seed");
  for (int i : order) {
    require(i >= 0 && size_t(i) < g.size(), "Bad lift order");
    auto rest = group_dp(C, s, seed.w, g, i).values;
    for (int j : g[i]) {
      I v = cap - rest[C - s[j]];
      require(v >= seed.w[j], "Invalid group lifting");
      seed.w[j] = v;
    }
  }
  require(group_dp(C, s, seed.w, g).values[C] <= cap, "Invalid lifted scale");
  return norm(seed.w, cap, label);
}
static std::vector<int> order_profit(const D &p) {
  std::vector<int> v(p.size());
  std::iota(v.begin(), v.end(), 0);
  std::stable_sort(v.begin(), v.end(),
                   [&](int a, int b) { return p[a] > p[b]; });
  return v;
}
static Pool covers(I C, const V &s, const Groups &g, const D &p) {
  Pool out;
  std::set<std::vector<int>> seen;
  for (bool longer : {false, true}) {
    std::vector<int> js;
    for (auto &group : g) {
      require(!group.empty(), "Empty item group");
      int best = group[0];
      for (int j : group)
        if (longer ? s[j] > s[best] : s[j] < s[best])
          best = j;
      js.push_back(best);
    }
    D lengths;
    for (int j : js)
      lengths.push_back(double(s[j]));
    for (auto order : {order_profit(lengths), order_profit(p)}) {
      std::vector<int> cover;
      I total = 0;
      for (int i : order) {
        cover.push_back(js[i]);
        total += s[js[i]];
        if (total > C)
          break;
      }
      if (total <= C)
        continue;
      auto copy = cover;
      for (auto it = copy.rbegin(); it != copy.rend(); ++it)
        if (total - s[*it] > C) {
          total -= s[*it];
          cover.erase(std::find(cover.begin(), cover.end(), *it));
        }
      auto key = cover;
      std::sort(key.begin(), key.end());
      if (!seen.insert(key).second)
        continue;
      V w(s.size());
      for (int j : cover)
        w[j] = 1;
      auto row = lift(C, s, {w, I(cover.size() - 1), ""}, g, order, "cover");
      if (row.b)
        out.push_back(row);
    }
  }
  return out;
}
static Pool ccm(I C, const V &s, const Groups &g) {
  for (I x : s)
    require(x > 0 && x <= C, "CCM1 requires fitting lengths");
  std::set<I> ks = {C / 2};
  for (I x : s)
    ks.insert(std::min(x, C - x));
  ks.erase(0);
  Pool out;
  for (I k : ks) {
    V pool;
    for (auto &group : g) {
      I m = C + 1;
      for (int j : group)
        if (s[j] >= k && 2 * s[j] <= C)
          m = std::min(m, s[j]);
      if (m <= C)
        pool.push_back(m);
    }
    std::sort(pool.begin(), pool.end());
    std::partial_sum(pool.begin(), pool.end(), pool.begin());
    auto count = [&](I c) {
      return I(std::upper_bound(pool.begin(), pool.end(), c) - pool.begin());
    };
    I b = count(C);
    if (!b)
      continue;
    V w;
    for (I x : s)
      w.push_back(2 * x > C ? b - count(C - x) : I(x >= k));
    out.push_back(norm(w, b, "CCM1:" + std::to_string(k)));
  }
  return out;
}
// Dynamically use the very same HiGHS binary as the application's highspy.
struct HighsAPI {
  void *lib = nullptr;
  void *(*create)();
  void (*destroy)(void *);
  int (*run)(void *);
  int (*setBool)(void *, const char *, int);
  int (*setInt)(void *, const char *, int);
  int (*setDouble)(void *, const char *, double);
  int (*addCols)(void *, int, const double *, const double *, const double *,
                 int, const int *, const int *, const double *);
  int (*addRows)(void *, int, const double *, const double *, int, const int *,
                 const int *, const double *);
  int (*solution)(const void *, double *, double *, double *, double *);
  int (*status)(const void *);
  int (*intInfo)(const void *, const char *, int *);
  int (*doubleInfo)(const void *, const char *, double *);
  int (*integrality)(void *, int, const int *, const int *);
  const char *(*version)();
  double (*runTime)(const void *);
  template <class T> void load(T &f, const char *n) {
    f = reinterpret_cast<T>(dlsym(lib, n));
    if (!f)
      throw std::runtime_error(std::string("Missing HiGHS symbol ") + n);
  }
  void init(const std::string &p) {
    if (lib)
      return;
    lib = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib)
      throw std::runtime_error(dlerror());
    try {
      auto size_fn =
          reinterpret_cast<int (*)()>(dlsym(lib, "Highs_getSizeofHighsInt"));
      require(size_fn && size_fn() == sizeof(int),
              "Unsupported HiGHS integer ABI");
      load(create, "Highs_create");
      load(destroy, "Highs_destroy");
      load(run, "Highs_run");
      load(setBool, "Highs_setBoolOptionValue");
      load(setInt, "Highs_setIntOptionValue");
      load(setDouble, "Highs_setDoubleOptionValue");
      load(addCols, "Highs_addCols");
      load(addRows, "Highs_addRows");
      load(solution, "Highs_getSolution");
      load(status, "Highs_getModelStatus");
      load(intInfo, "Highs_getIntInfoValue");
      load(doubleInfo, "Highs_getDoubleInfoValue");
      load(integrality, "Highs_changeColsIntegralityBySet");
      load(version, "Highs_version");
      load(runTime, "Highs_getRunTime");
    } catch (...) {
      dlclose(lib);
      lib = nullptr;
      throw;
    }
  }
} highs;
static void check_highs(int s, const char *operation) {
  if (s < 0)
    throw std::runtime_error(std::string("HiGHS rejected: ") + operation);
}
#define ok(call) check_highs((call), #call)
struct Sol {
  D y, dual;
  int status = 0;
  bool primal = false, dual_valid = false;
  double mip_bound = std::numeric_limits<double>::quiet_NaN();
};
// Own one solver for an append-only sequence of the same LP. HiGHS retains
// its basis when rows are added. Exact certificates always use all original
// rows.
class LpSession {
  void *h = nullptr;
  int n;
  bool integer;
  bool compact;
  size_t loaded = 0;
  std::vector<size_t> row_ids;
  std::unordered_map<uint64_t, std::vector<size_t>> signatures;
  bool retain(const Pool &rows, size_t row) {
    if (!compact)
      return true;
    const Row &r = rows[row];
    I g = r.b;
    for (I v : r.w)
      g = std::gcd(g, v);
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&](I x) {
      hash ^= uint64_t(x);
      hash *= 1099511628211ULL;
    };
    mix(r.b / g);
    for (I v : r.w)
      mix(v / g);
    auto &bucket = signatures[hash];
    for (size_t other : bucket) {
      const Row &q = rows[other];
      bool same = true;
      for (size_t j = 0; j < r.w.size(); ++j)
        if (__int128(r.w[j]) * q.b != __int128(q.w[j]) * r.b) {
          same = false;
          break;
        }
      if (same)
        return false;
    }
    bucket.push_back(row);
    return true;
  }

public:
  LpSession(const D &p, bool is_integer = false, bool deduplicate = false)
      : n(int(p.size())), integer(is_integer), compact(deduplicate) {
    require(highs.lib, "HiGHS not initialized");
    require(p.size() < size_t(INT_MAX), "Model too large");
    Timer setup("lp_setup");
    h = highs.create();
    require(h != nullptr, "Could not create HiGHS model");
    try {
      ok(highs.setBool(h, "output_flag",
                       std::getenv("NATIVE_BOUNDS_DEBUG") ? 1 : 0));
      ok(highs.setInt(h, "threads", 1));
      if (integer)
        ok(highs.setDouble(h, "mip_rel_gap", 0));

      D cost = p, lo(n, 0), hi(n, 1);
      for (auto &x : cost)
        x = -x;
      std::vector<int> zero(n + 1);
      ok(highs.addCols(h, n, cost.data(), lo.data(), hi.data(), 0, zero.data(),
                       nullptr, nullptr));

      if (integer) {
        std::vector<int> ix(n), types(n, 1);
        std::iota(ix.begin(), ix.end(), 0);
        ok(highs.integrality(h, n, ix.data(), types.data()));
      }
    } catch (...) {
      highs.destroy(h);
      h = nullptr;
      throw;
    }
  }
  LpSession(const LpSession &) = delete;
  LpSession &operator=(const LpSession &) = delete;
  ~LpSession() {
    if (h)
      highs.destroy(h);
  }
  Sol solve(const Pool &rows, double seconds, double deadline = INFINITY) {
    require(rows.size() >= loaded && rows.size() < size_t(INT_MAX),
            "Invalid append-only LP rows");
    Timer setup("lp_setup");
    if (rows.size() > loaded) {
      D values;
      std::vector<int> start, indices;
      for (size_t row = loaded; row < rows.size(); ++row) {
        const auto &r = rows[row];
        require(r.b > 0 && r.w.size() == size_t(n), "Invalid model row");
        if (!retain(rows, row))
          continue;
        row_ids.push_back(row);
        start.push_back(int(values.size()));
        double inv = 1.0 / double(r.b);
        for (int j = 0; j < n; j++)
          if (r.w[j]) {
            indices.push_back(j);
            values.push_back(double(r.w[j]) * inv);
          }
        require(values.size() < size_t(INT_MAX), "Too many nonzeros");
      }
      start.push_back(int(values.size()));
      size_t added = start.size() - 1;
      if (added) {
        D rl(added, -std::numeric_limits<double>::infinity()), ru(added, 1);
        ok(highs.addRows(h, int(added), rl.data(), ru.data(),
                         int(values.size()), start.data(), indices.data(),
                         values.data()));
      }

      loaded = rows.size();
    }
    // HiGHS keeps a cumulative run timer across reoptimizations. Grant this
    // call its own allowance, already capped by the external deadline.
    ok(highs.setDouble(
        h, "time_limit",
        highs.runTime(h) +
            std::max(.001, std::min(seconds, deadline - now()))));
    setup.stop();
    Timer run_timer("lp_solve");
    ok(highs.run(h));
    double run_seconds = profiling ? now() - run_timer.start : 0;
    run_timer.stop();
    Timer extract("lp_extract");
    Sol s;
    s.status = highs.status(h);
    s.y.assign(n, 0);
    s.dual.assign(rows.size(), 0);
    D cd(n), rv(row_ids.size()), rd(row_ids.size());
    int got = highs.solution(h, s.y.data(), cd.data(), rv.data(), rd.data());
    for (size_t j = 0; j < row_ids.size(); ++j)
      s.dual[row_ids[j]] = rd[j];
    int ps = 0, ds = 0;
    highs.intInfo(h, "primal_solution_status", &ps);
    highs.intInfo(h, "dual_solution_status", &ds);
    s.primal = got >= 0 && ps == 2;
    s.dual_valid = got >= 0 && ds == 2;
    if (!s.primal)
      std::fill(s.y.begin(), s.y.end(), 0);
    if (integer)
      highs.doubleInfo(h, "mip_dual_bound", &s.mip_bound);
    if (profiling) {
      int iterations = 0;
      highs.intInfo(h, "simplex_iteration_count", &iterations);
      solve_records.push_back({rows.size(), row_ids.size(), n, integer,
                               run_seconds, s.status, iterations});
    }

    return s;
  }
};
static Sol solve_lp(const D &p, const Pool &rows, double seconds,
                    bool integer = false) {
  LpSession model(p, integer);
  return model.solve(rows, seconds);
}
static Q limit_denominator(Q x, long max = 10000000) {
  if (x.get_den() <= max)
    return x;
  B p0 = 0, q0 = 1, p1 = 1, q1 = 0, n = x.get_num(), d = x.get_den();
  while (true) {
    B a = n / d, q2 = q0 + a * q1;
    if (q2 > max)
      break;
    B tmp = p0 + a * p1;
    p0 = p1;
    p1 = tmp;
    q0 = q1;
    q1 = q2;
    tmp = n - a * d;
    n = d;
    d = tmp;
  }
  B k = (B(max) - q0) / q1;
  Q b1(p0 + k * p1, q0 + k * q1), b2(p1, q1);
  b1.canonicalize();
  b2.canonicalize();
  Q d1 = b1 - x, d2 = b2 - x;
  if (d1 < 0)
    d1 = -d1;
  if (d2 < 0)
    d2 = -d2;
  return d2 <= d1 ? b2 : b1;
}
struct Cert {
  Q upper;
  D y;
  std::vector<std::pair<int, Q>> multipliers;
  int status = 0;
};
static Cert certificate(const D &p, const Pool &rows, const Sol &s) {
  Timer timing("certificate");
  Cert c;
  c.y = s.y;
  c.status = s.status;
  std::vector<Q> z;
  for (double v : p)
    z.push_back(fraction(v));
  if (s.dual_valid)
    for (size_t r = 0; r < rows.size(); r++) {
      Q l = limit_denominator(fraction(std::max(0., -s.dual[r])));
      if (l == 0)
        continue;
      c.upper += l;
      c.multipliers.push_back({int(r), l});
      for (size_t j = 0; j < p.size(); j++)
        if (rows[r].w[j])
          z[j] -= l * rat(rows[r].w[j]) / rat(rows[r].b);
    }
  for (auto &q : z)
    if (q > 0)
      c.upper += q;
  return c;
}
static Cert certified(const D &p, const Pool &r, double t) {
  return certificate(p, r, solve_lp(p, r, t));
}
static Row optimize_axis(I C, const V &s, const Groups &g, const D &obj,
                         int rounds = 16) {
  if (obj.empty() || *std::max_element(obj.begin(), obj.end()) <= 0)
    return {};
  Pool patterns;
  std::set<std::vector<int>> seen;
  Row last;
  for (int step = 0; step < rounds; step++) {
    auto sol = solve_lp(obj, patterns, .5);
    if (!sol.primal)
      break;
    V w;
    for (double v : sol.y)
      w.push_back(I(std::max(0., std::min(10000., std::floor(10000 * v)))));
    auto dp = group_dp(C, s, w, g, -1, true);
    I cap = dp.values[C];
    if (cap)
      last = norm(w, cap, "SLP:round" + std::to_string(step + 1));
    if (cap <= 10000 || !seen.insert(dp.pattern).second)
      break;
    V pw(s.size());
    for (int j : dp.pattern)
      pw[j] = 1;
    patterns.push_back({pw, 1, ""});
  }
  return last;
}
static double score(const D &y, const Row &m) {
  double z = 0;
  for (size_t j = 0; j < y.size(); j++)
    z += y[j] * (double(m.w[j]) / double(m.b));
  return z;
}
static Pool ranked(Pool p, const D &y, size_t n) {
  std::stable_sort(p.begin(), p.end(), [&](const Row &a, const Row &b) {
    return score(y, a) > score(y, b);
  });
  if (p.size() > n)
    p.resize(n);
  return p;
}
struct Model {
  Shape C;
  std::vector<Item> items;
  std::vector<Shape> dims;
  std::vector<int> owners;
  Groups groups;
  D p;
  Pool rows;
  py::dict meta;
};
static V lengths(const Model &m, int k) {
  V s;
  for (auto &d : m.dims)
    s.push_back(d[k]);
  return s;
}
static Pools initial(const Model &m) {
  Pools pools;
  for (int k = 0; k < 3; k++)
    pools[k] = axis(m.C[k], lengths(m, k), "rounding", true);
  return pools;
}
static Pools expand(const Model &m, Pools pools, const std::string &family,
                    const D &y) {
  if (family == "continue")
    return pools;
  D profits;
  for (auto &i : m.items)
    profits.push_back(i.p);
  for (int k = 0; k < 3; k++) {
    I c = m.C[k];
    V s = lengths(m, k);
    Pool add;
    if (family == "fs20" || family == "fs40") {
      for (int j = 0; j <= (family == "fs20" ? 20 : 40); j++)
        add.push_back(fs(c, s, j));
    } else if (family == "ccm1")
      add = ccm(c, s, m.groups);
    else if (family == "lifting") {
      Pool seeds;
      for (int j : {0, 1, 2, 4})
        seeds.push_back(fs(c, s, j));
      auto old = ranked(axis(c, s, "rounding", true), y, 2);
      seeds.insert(seeds.end(), old.begin(), old.end());
      auto order = order_profit(profits);
      for (size_t a = 0; a < seeds.size(); a++)
        for (bool rev : {false, true}) {
          auto o = order;
          if (rev)
            std::reverse(o.begin(), o.end());
          auto v = lift(c, s, seeds[a], m.groups, o,
                        "lift:" + std::to_string(a) + ":" +
                            (rev ? "True" : "False"));
          if (v.b)
            add.push_back(v);
        }
    } else if (family == "covers")
      add = covers(c, s, m.groups, profits);
    else if (family == "phi_composed") {
      for (I q : {2, 3, 4})
        for (I p = 1; p < (c * q + 1) / 2; p++) {
          I K = c * q / p;
          V w;
          for (I t : s)
            w.push_back(2 * t > c ? K - (c - t) * q / p : I(t * q >= p));
          add.push_back(
              norm(w, K, "phi:" + std::to_string(p) + "/" + std::to_string(q)));
        }
      for (auto &seed : ranked(pools[k], y, 4))
        for (int j : {1, 2, 4}) {
          auto z = fs(seed.b, seed.w, j);
          z.label = "compose";
          add.push_back(z);
        }
    } else if (family == "slp")
      continue;
    else
      throw std::invalid_argument("Unknown candidate family: " + family);
    pools[k].insert(pools[k].end(), add.begin(), add.end());
    pools[k] = frontier(pools[k]);
  }
  if (family == "slp") {
    std::array<Row, 3> triplet;
    for (int k = 0; k < 3; k++)
      triplet[k] = ranked(pools[k], y, 1).at(0);
    for (int cycle = 0; cycle < 2; cycle++)
      for (int k = 0; k < 3; k++) {
        D obj = y;
        for (int j = 0; j < 3; j++)
          if (j != k)
            for (size_t t = 0; t < y.size(); t++)
              obj[t] *= double(triplet[j].w[t]) / double(triplet[j].b);
        auto v = optimize_axis(m.C[k], lengths(m, k), m.groups, obj);
        if (v.b) {
          if (score(obj, v) + 1e-10 >= score(obj, triplet[k]))
            triplet[k] = v;
          pools[k].push_back(v);
          pools[k] = frontier(pools[k]);
        }
      }
  }
  return pools;
}
static Row product(const Row &a, const Row &b, const Row &c) {
  std::vector<B> w;
  for (size_t j = 0; j < a.w.size(); j++)
    w.push_back(big(a.w[j]) * big(b.w[j]) * big(c.w[j]));
  return norm(w, big(a.b) * big(b.b) * big(c.b), "product");
}
static Pool separate(const Pools &pools, const D &y, int limit = 256) {
  require(limit >= 0, "Negative separation limit");
  struct Hit {
    double score;
    size_t a, b, c;
  };
  std::vector<Hit> hits;
  std::array<std::vector<D>, 3> f;
  for (int k = 0; k < 3; k++)
    for (auto &r : pools[k]) {
      require(r.w.size() == y.size(), "Wrong scale width");
      D v;
      for (I w : r.w)
        v.push_back(double(w) / double(r.b));
      f[k].push_back(std::move(v));
    }
  for (size_t a = 0; a < f[0].size(); a++) {
    D ya = y;
    for (size_t j = 0; j < y.size(); j++)
      ya[j] *= f[0][a][j];
    for (size_t b = 0; b < f[1].size(); b++)
      for (size_t c = 0; c < f[2].size(); c++) {
        double v = 0;
        for (size_t j = 0; j < y.size(); j++)
          v += f[1][b][j] * f[2][c][j] * ya[j];
        if (v > 1 + 1e-8)
          hits.push_back({v, a, b, c});
      }
  }
  std::stable_sort(hits.begin(), hits.end(),
                   [](auto &a, auto &b) { return a.score > b.score; });
  if (hits.size() > size_t(limit))
    hits.resize(limit);
  Pool rows;
  std::set<std::pair<I, V>> seen;
  for (auto &h : hits) {
    Row r = product(pools[0][h.a], pools[1][h.b], pools[2][h.c]);
    if (seen.insert({r.b, r.w}).second)
      rows.push_back(r);
  }
  return rows;
}
static B volume(const Shape &d) { return big(d[0]) * big(d[1]) * big(d[2]); }
static void orientation_model(Model &m, bool rotate) {
  m.groups.resize(m.items.size());
  for (size_t i = 0; i < m.items.size(); i++) {
    auto d = m.items[i].d;
    std::vector<Shape> os;
    if (rotate) {
      std::sort(d.begin(), d.end());
      do {
        os.push_back(d);
      } while (std::next_permutation(d.begin(), d.end()));
    } else
      os.push_back(d);
    for (auto &o : os)
      if (o[0] <= m.C[0] && o[1] <= m.C[1] && o[2] <= m.C[2]) {
        m.groups[i].push_back(int(m.dims.size()));
        m.dims.push_back(o);
        m.owners.push_back(int(i));
        m.p.push_back(m.items[i].p);
      }
    require(!m.groups[i].empty(), "Item has no fitting orientation");
  }
}
static std::map<I, B> partition(Shape d) {
  std::sort(d.begin(), d.end(), std::greater<I>());
  I a = d[0], b = d[1], s = d[2];
  if (!s)
    return {};
  if (s == 1)
    return {{1, big(a) * big(b)}};
  I ka = a / s, ra = a % s, kb = b / s, rb = b % s;
  std::map<I, B> out = {{s, big(ka) * big(kb)}};
  for (Shape r : std::vector<Shape>{{ra, b, s}, {ka * s, rb, s}})
    if (*std::min_element(r.begin(), r.end()) > 0)
      for (auto &kv : partition(r))
        out[kv.first] += kv.second;
  return out;
}
static Pool prune(const Pool &raw, const Row &base) {
  Pool out = {base};
  std::set<V> seen = {base.w};
  for (auto &r : raw) {
    bool weaker = true;
    for (size_t j = 0; j < r.w.size(); j++)
      if (r.w[j] > base.w[j]) {
        weaker = false;
        break;
      }
    if (!weaker && seen.insert(r.w).second)
      out.push_back(r);
  }
  return out;
}
static Row unscaled(const std::vector<B> &w, I b) {
  Row r;
  r.b = b;
  B sum = 0;
  for (auto &v : w) {
    r.w.push_back(small(v));
    sum += v;
  }
  require(sum < (B(1) << 60), "Unscaled activity too large");
  return r;
}
static Pool cubes(const Shape &C, const std::vector<Item> &items) {
  I Vc = small(volume(C));
  std::vector<std::map<I, B>> parts;
  std::set<I> sizes;
  for (auto &i : items) {
    parts.push_back(partition(i.d));
    for (auto &kv : parts.back())
      if (kv.first > 1)
        sizes.insert(kv.first);
  }
  V s(sizes.begin(), sizes.end());
  Pools maps;
  for (int k = 0; k < 3; k++)
    maps[k] = thresholds(C[k], s);
  Pool raw;
  auto histogram = [&](const std::vector<B> &coef) {
    std::vector<B> w(items.size());
    for (size_t i = 0; i < items.size(); i++)
      for (size_t j = 0; j < s.size(); j++) {
        auto it = parts[i].find(s[j]);
        if (it != parts[i].end())
          w[i] += coef[j] * it->second;
      }
    raw.push_back(unscaled(w, Vc));
  };
  for (auto &a : maps[0])
    for (auto &b : maps[1])
      for (auto &c : maps[2]) {
        std::vector<B> w;
        for (size_t j = 0; j < s.size(); j++)
          w.push_back(big(a.w[j]) * big(b.w[j]) * big(c.w[j]));
        histogram(w);
      }
  for (int k = 0; k < 3; k++) {
    std::vector<B> w;
    for (I t : s)
      w.push_back((2 * t > C[(k + 1) % 3] && 2 * t > C[(k + 2) % 3])
                      ? big(t) * big(Vc / C[k])
                      : B(0));
    histogram(w);
  }
  std::vector<B> w;
  for (I t : s)
    w.push_back(2 * t > *std::max_element(C.begin(), C.end()) ? big(Vc) : B(0));
  histogram(w);
  w.clear();
  for (auto &i : items)
    w.push_back(volume(i.d));
  return prune(raw, unscaled(w, Vc));
}
static Pool boxes(const Model &m) {
  Pools maps;
  for (int k = 0; k < 3; k++)
    maps[k] = thresholds(m.C[k], lengths(m, k));
  Pool raw;
  I Vc = small(volume(m.C));
  for (auto &a : maps[0])
    for (auto &b : maps[1])
      for (auto &c : maps[2]) {
        std::vector<B> w;
        for (size_t j = 0; j < m.dims.size(); j++)
          w.push_back(big(a.w[j]) * big(b.w[j]) * big(c.w[j]));
        raw.push_back(unscaled(w, Vc));
      }
  std::vector<B> base;
  for (auto &d : m.dims)
    base.push_back(volume(d));
  return prune(raw, unscaled(base, Vc));
}
static std::pair<Pool, py::dict>
products(const Model &m, const std::string &family, bool data) {
  Pools maps;
  std::vector<int> counts;
  for (int k = 0; k < 3; k++) {
    maps[k] = axis(m.C[k], lengths(m, k), family, data);
    counts.push_back(int(maps[k].size()));
  }
  Pool rows;
  std::set<std::pair<I, V>> seen;
  B Vbig = volume(m.C);
  I Vc = Vbig.get_si();
  V volumes;
  for (auto &d : m.dims)
    volumes.push_back(volume(d).get_si());
  for (auto &a : maps[0])
    for (auto &b : maps[1])
      for (auto &c : maps[2]) {
        // Fast exact path only if every triple product fits int64. Comparisons
        // fit int128 because physical volumes are capped at 2^50. Otherwise use
        // GMP.
        bool fast =
            a.b < (I(1) << 21) && b.b < (I(1) << 21) && c.b < (I(1) << 21);
        if (fast) {
          I cap = a.b * b.b * c.b;
          V w;
          bool weak = true;
          for (size_t j = 0; j < m.dims.size(); j++) {
            require(a.w[j] <= a.b && b.w[j] <= b.b && c.w[j] <= c.b,
                    "Invalid single-item scale");
            I v = a.w[j] * b.w[j] * c.w[j];
            w.push_back(v);
            if (__int128(v) * Vc > __int128(volumes[j]) * cap)
              weak = false;
          }
          if (weak)
            continue;
          Row r = norm(std::move(w), cap);
          if (seen.insert({r.b, r.w}).second)
            rows.push_back(std::move(r));
        } else {
          B cap = big(a.b) * big(b.b) * big(c.b);
          std::vector<B> w;
          bool weak = true;
          for (size_t j = 0; j < m.dims.size(); j++) {
            w.push_back(big(a.w[j]) * big(b.w[j]) * big(c.w[j]));
            if (w.back() * Vbig > big(volumes[j]) * cap)
              weak = false;
          }
          if (weak)
            continue;
          Row r = norm(w, cap);
          if (seen.insert({r.b, r.w}).second)
            rows.push_back(std::move(r));
        }
      }
  py::dict stats;
  stats["axis_maps"] = counts;
  stats["product_candidates"] = py::int_(I(counts[0]) * counts[1] * counts[2]);
  stats["retained_product_rows"] = rows.size();
  return {rows, stats};
}
static std::pair<Pool, py::dict> conflicts(const Model &m) {
  size_t n = m.items.size(), nv = m.dims.size();
  std::vector<std::vector<bool>> compatible(n, std::vector<bool>(n));
  Pool rows;
  for (size_t j = 0; j < nv; j++)
    for (size_t k = j + 1; k < nv; k++) {
      int a = m.owners[j], b = m.owners[k];
      if (a == b)
        continue;
      bool bad = true;
      for (int t = 0; t < 3; t++)
        if (m.dims[j][t] + m.dims[k][t] <= m.C[t])
          bad = false;
      if (bad) {
        V w(nv);
        w[j] = w[k] = 1;
        rows.push_back({w, 1, ""});
      } else
        compatible[a][b] = compatible[b][a] = true;
    }
  size_t edges = rows.size();
  D degree(n);
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < n; j++)
      if (i != j && !compatible[i][j])
        degree[i]++;
  auto order = order_profit(degree);
  std::set<std::vector<int>> cliques;
  for (int seed : order) {
    std::vector<int> clique = {seed};
    for (int i : order)
      if (i != seed) {
        bool add = true;
        for (int j : clique)
          if (compatible[i][j])
            add = false;
        if (add)
          clique.push_back(i);
      }
    if (clique.size() > 2) {
      std::sort(clique.begin(), clique.end());
      cliques.insert(clique);
    }
  }
  for (auto &clique : cliques) {
    V w(nv);
    for (size_t j = 0; j < nv; j++)
      w[j] = std::binary_search(clique.begin(), clique.end(), m.owners[j]);
    rows.push_back({w, 1, ""});
  }
  py::dict stats;
  stats["orientation_pair_cuts"] = edges;
  stats["item_clique_cuts"] = cliques.size();
  return {rows, stats};
}
static std::string status_name(int s) {
  switch (s) {
  case 7:
    return "Optimal";
  case 13:
    return "Time limit reached";
  case 6:
    return "Empty";
  default:
    return "HiGHS status " + std::to_string(s);
  }
}
static py::dict cert_dict(const Cert &c) {
  py::dict d;
  d["status"] = status_name(c.status);
  py::list ms;
  for (auto &[r, q] : c.multipliers)
    ms.append(py::make_tuple(r, pybig(q.get_num()), pybig(q.get_den())));
  d["multipliers"] = ms;
  d["exact_bound"] = pairq(c.upper);
  return d;
}
static std::vector<std::string> defaults = {"fs20", "fs40", "lifting", "covers",
                                            "phi_composed"};
static py::dict strengthen(Model &m, const std::vector<std::string> &families,
                           double deadline) {
  double start = now();
  double lp_limit = 5.;
  if (const char *override_limit = std::getenv("PACKING_BOUNDS_LP_SECONDS")) {
    lp_limit = std::stod(override_limit);
    require(lp_limit > 0 && std::isfinite(lp_limit),
            "Invalid LP limit override");
  }
  auto remaining = [&]() {
    return std::max(.001, std::min(lp_limit, deadline - now()));
  };
  Timer initial_timer("axis_initial");
  auto pools = initial(m);
  initial_timer.stop();
  bool reuse = true;
  if (const char *v = std::getenv("PACKING_BOUNDS_REUSE_LP")) {
    require(std::string(v) == "0" || std::string(v) == "1",
            "PACKING_BOUNDS_REUSE_LP must be 0 or 1");
    reuse = std::string(v) == "1";
  }
  bool compact = true;
  if (const char *v = std::getenv("PACKING_BOUNDS_COMPACT_LP")) {
    require(std::string(v) == "0" || std::string(v) == "1",
            "PACKING_BOUNDS_COMPACT_LP must be 0 or 1");
    compact = std::string(v) == "1";
  }
  std::unique_ptr<LpSession> root;
  if (reuse)
    root = std::make_unique<LpSession>(m.p, false, compact);
  auto root_certified = [&]() {
    return root ? certificate(m.p, m.rows,
                              root->solve(m.rows, remaining(), deadline))
                : certified(m.p, m.rows, remaining());
  };
  Cert best = root_certified();
  D y = best.y;
  py::dict baseline;
  baseline["exact_lp_upper"] = pairq(best.upper);
  baseline["certificate"] = cert_dict(best);
  baseline["rows"] = m.rows.size();
  py::list stages;
  for (auto &family : families) {
    if (now() >= deadline)
      break;
    double t = now();
    size_t old = m.rows.size();
    Timer expansion("expand:" + family);
    pools = expand(m, pools, family, y);
    expansion.stop();
    for (int round = 0; round < 2; round++) {
      if (now() >= deadline)
        break;
      Timer separation("separate");
      auto rows = separate(pools, y);
      separation.stop();
      if (rows.empty())
        break;
      m.rows.insert(m.rows.end(), rows.begin(), rows.end());
      auto c = root_certified();
      y = c.y;
      if (c.upper < best.upper)
        best = c;
    }
    py::dict stage;
    stage["family"] = family;
    stage["added_rows"] = m.rows.size() - old;
    stage["axis_maps"] = std::vector<int>{
        int(pools[0].size()), int(pools[1].size()), int(pools[2].size())};
    stage["exact_lp_upper"] = pairq(best.upper);
    stage["certificate"] = cert_dict(best);
    stage["rows"] = m.rows.size();
    stage["seconds"] = now() - t;
    stages.append(stage);
  }
  py::dict meta;
  meta["version"] = "ep3-candidates-v2.1";
  meta["backend"] = "native-cpp-gmp";
  meta["reuse_lp"] = reuse;
  meta["compact_lp"] = reuse && compact;
  meta["families"] = families;
  meta["stages"] = stages;
  meta["seconds"] = now() - start;
  meta["baseline"] = baseline;
  meta["root_lp_certificate"] = cert_dict(best);
  meta["exact_lp_upper"] = pairq(best.upper);
  return meta;
}
static void build(Model &m, bool rotate, const std::string &stage,
                  const std::vector<std::string> &families, double deadline) {
  Timer base_timer("base_construction");
  orientation_model(m, rotate);
  I Vc = small(volume(m.C));
  if (stage == "volume" || stage == "cube") {
    m.dims.clear();
    m.owners.clear();
    m.groups.clear();
    m.p.clear();
    for (size_t i = 0; i < m.items.size(); i++) {
      m.dims.push_back(m.items[i].d);
      m.owners.push_back(int(i));
      m.groups.push_back({int(i)});
      m.p.push_back(m.items[i].p);
    }
    if (stage == "cube")
      m.rows = cubes(m.C, m.items);
    else {
      V w;
      for (auto &i : m.items)
        w.push_back(small(volume(i.d)));
      m.rows = {{w, Vc, ""}};
    }
    return;
  }
  m.rows = boxes(m);
  if (stage != "boxes") {
    auto cr = cubes(m.C, m.items);
    Pool raw(m.rows.begin() + 1, m.rows.end());
    for (size_t r = 1; r < cr.size(); r++) {
      V w;
      for (int i : m.owners)
        w.push_back(cr[r].w[i]);
      raw.push_back({w, Vc, ""});
    }
    m.rows = prune(raw, m.rows[0]);
  }
  for (auto &g : m.groups) {
    V w(m.p.size());
    for (int j : g)
      w[j] = 1;
    m.rows.push_back({w, 1, ""});
  }
  m.meta["stage"] = stage;
  m.meta["baseline_rows"] = m.rows.size();
  m.meta["backend"] = "native-cpp-gmp";
  py::list stages;
  m.meta["stages"] = stages;
  if (stage == "boxes" || stage == "combined")
    return;
  for (auto name : {"floor_mixed", "rounding_mixed", "data_mixed"}) {
    auto result =
        products(m, std::string(name) == "floor_mixed" ? "floor" : "rounding",
                 std::string(name) == "data_mixed");
    m.rows.insert(m.rows.end(), result.first.begin(), result.first.end());
    result.second["stage"] = name;
    stages.append(result.second);
    if (stage == name)
      return;
  }
  auto result = conflicts(m);
  m.rows.insert(m.rows.end(), result.first.begin(), result.first.end());
  result.second["stage"] = "full";
  stages.append(result.second);
  require(stage == "full" || stage == "enhanced", "Unknown bound stage");
  base_timer.stop();
  if (stage == "enhanced" && now() < deadline)
    m.meta["candidates"] = strengthen(m, families, deadline);
}
static Q fractional(const Shape &C, const std::vector<Item> &items) {
  std::vector<std::pair<B, Q>> v;
  for (auto &i : items)
    v.push_back({volume(i.d), fraction(i.p)});
  std::stable_sort(v.begin(), v.end(), [](auto &a, auto &b) {
    return a.second / Q(a.first) > b.second / Q(b.first);
  });
  B remaining = volume(C);
  Q total;
  for (auto &[vol, p] : v) {
    B used = std::min(vol, remaining);
    total += p * rational(used, vol);
    remaining -= used;
    if (remaining == 0)
      break;
  }
  return total;
}
static std::pair<B, std::string> exact_volume(const Shape &C,
                                              const std::vector<Item> &items) {
  B Vc = volume(C), total = 0, mx = 0;
  for (auto &i : items) {
    require(std::floor(i.p) == i.p && i.p >= 0, "Integer profits required");
    total += fraction(i.p).get_num();
    mx = std::max(mx, volume(i.d));
  }
  if (total <= 2000000 && Vc + mx < (B(1) << 62)) {
    I V = Vc.get_si(), n = total.get_si(), high = 0;
    std::vector<I> dp(n + 1, V + 1);
    dp[0] = 0;
    for (auto &i : items) {
      I p = I(i.p), vol = volume(i.d).get_si();
      if (!p)
        continue;
      for (I j = high; j >= 0; j--)
        dp[j + p] = std::min(dp[j + p], dp[j] + vol);
      high += p;
    }
    for (I j = n; j >= 0; j--)
      if (dp[j] <= V)
        return {big(j), "exact 0-1 volume DP"};
  }
  Q q = fractional(C, items);
  return {B(q.get_num() / q.get_den()), "exact fractional volume fallback"};
}
// Binding-only conversions: all combinatorial/numerical work above is C++.
static std::vector<Item> items_from(py::iterable items) {
  std::vector<Item> out;
  for (auto entry : items) {
    auto t = py::cast<py::sequence>(entry);
    Shape d = py::cast<Shape>(t[0]);
    double p = py::cast<double>(t[1]);
    require(std::isfinite(p) && p >= 0, "Invalid profit");
    for (I x : d)
      require(x > 0 && x <= 1000000, "Invalid item dimension");
    require(volume(d) <= (B(1) << 50), "Item volume exceeds range");
    out.push_back({d, p});
  }
  return out;
}
static Model model_from(Shape C, py::iterable items) {
  for (I x : C)
    require(x > 0 && x <= 1000000, "Invalid capacity");
  require(volume(C) <= (B(1) << 50), "Container volume exceeds range");
  Model m;
  m.C = C;
  m.items = items_from(items);
  Q sum;
  for (auto &i : m.items)
    sum += fraction(i.p);
  require(sum <= Q(B(1) << 50), "Profit total exceeds range");
  return m;
}
static py::tuple csr_out(const Pool &rows, size_t n) {
  Timer marshal("marshal");
  std::vector<int64_t> indptr = {0}, indices;
  D data, b;
  for (auto &r : rows) {
    for (size_t j = 0; j < n; j++)
      if (r.w[j]) {
        indices.push_back(I(j));
        data.push_back(double(r.w[j]));
      }
    indptr.push_back(I(data.size()));
    b.push_back(double(r.b));
  }
  auto array = [](auto &v) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    py::array_t<T> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
  };
  return py::make_tuple(array(data), array(indices), array(indptr), array(b));
}
static Pool rows_from(py::sequence csr) {
  auto data =
      py::array_t<double, py::array::c_style | py::array::forcecast>(csr[0]);
  auto ix = py::array_t<I, py::array::c_style | py::array::forcecast>(csr[1]);
  auto ptr = py::array_t<I, py::array::c_style | py::array::forcecast>(csr[2]);
  auto b =
      py::array_t<double, py::array::c_style | py::array::forcecast>(csr[3]);
  size_t n = py::cast<size_t>(csr[4]);
  require(ptr.size() == b.size() + 1 && ix.size() == data.size(),
          "Invalid CSR dimensions");
  require(ptr.at(0) == 0 && ptr.at(ptr.size() - 1) == data.size(),
          "Invalid CSR pointers");
  Pool rows;
  for (py::ssize_t r = 0; r < b.size(); r++) {
    double bv = b.at(r);
    require(std::isfinite(bv) && bv > 0 && bv < std::ldexp(1., 53) &&
                std::floor(bv) == bv,
            "Noninteger or out-of-range capacity");
    V w(n);
    require(ptr.at(r) >= 0 && ptr.at(r) <= ptr.at(r + 1),
            "Invalid CSR pointers");
    for (I k = ptr.at(r); k < ptr.at(r + 1); k++) {
      double v = data.at(k);
      I j = ix.at(k);
      require(j >= 0 && size_t(j) < n && v >= 0 && v < std::ldexp(1., 53) &&
                  std::floor(v) == v,
              "Noninteger or out-of-range row");
      require(w[j] == 0, "Duplicate CSR index");
      w[j] = I(v);
    }
    rows.push_back({w, I(bv), ""});
  }
  return rows;
}
static py::tuple row_out(const Row &r) {
  if (!r.b)
    return py::make_tuple();
  py::array_t<I> a(r.w.size());
  std::copy(r.w.begin(), r.w.end(), a.mutable_data());
  return py::make_tuple(a, r.b, r.label);
}
static Row row_from(py::sequence r) {
  return {py::cast<V>(r[0]), py::cast<I>(r[1]), py::str(r[2])};
}
static py::list pool_out(const Pool &p) {
  py::list out;
  for (auto &r : p)
    out.append(row_out(r));
  return out;
}
static Pool pool_from(py::iterable p) {
  Pool out;
  for (auto r : p)
    out.push_back(row_from(py::cast<py::sequence>(r)));
  return out;
}
static py::dict build_api(Shape C, py::iterable items, bool rotate,
                          const std::string &stage,
                          std::vector<std::string> families, double seconds) {
  Model m = model_from(C, items);
  if (!m.items.empty())
    build(m, rotate, stage, families,
          std::isinf(seconds) ? seconds : now() + seconds);
  py::dict out;
  out["p"] = m.p;
  out["csr"] = csr_out(m.rows, m.p.size());
  out["owners"] = m.owners;
  out["dims"] = m.dims;
  out["metadata"] = m.meta;
  return out;
}
static py::dict run_api(Shape C, py::iterable items, bool rotate,
                        const std::string &stage, bool integer, double seconds,
                        std::vector<std::string> families,
                        py::object progress) {
  require(seconds > 0 && std::isfinite(seconds), "Invalid time limit");
  double start = now();
  Model m = model_from(C, items);
  py::dict out;
  if (m.items.empty()) {
    out["upper_bound"] = 0.;
    out["model_value"] = 0.;
    out["status"] = "Optimal";
    out["seconds"] = 0.;
    out["rows"] = 0;
    out["variables"] = 0;
    return out;
  }
  build(m, rotate, stage, families, std::numeric_limits<double>::infinity());
  Q upper = fractional(C, m.items);
  std::string source = "exact fractional volume";
  if (m.meta.contains("candidates")) {
    auto c = py::cast<py::dict>(m.meta["candidates"]);
    auto pair = py::cast<py::sequence>(c["exact_lp_upper"]);
    Q q = rational(B(py::str(pair[0]).cast<std::string>()),
                   B(py::str(pair[1]).cast<std::string>()));
    if (q < upper) {
      upper = q;
      source = "exact rational LP certificate";
    }
  }
  out["construction_seconds"] = now() - start;
  if (!progress.is_none()) {
    py::dict fallback;
    fallback["upper_bound"] = std::nextafter(upper.get_d(), INFINITY);
    fallback["model_value"] = py::none();
    fallback["status"] = "Time limit (certified fallback)";
    fallback["bound_source"] = source;
    fallback["solver"] = "native worker wall-time guard";
    fallback["rows"] = m.rows.size();
    fallback["variables"] = m.p.size();
    fallback["seconds"] = now() - start;
    fallback["construction_seconds"] = now() - start;
    fallback["solver_time_limit"] = seconds;
    fallback["metadata"] = m.meta;
    py::dict event;
    event["phase"] = "solving";
    event["fallback"] = fallback;
    progress(event);
  }
  double solve_start = now(), deadline = solve_start + seconds;
  int status = 13, rounds = 0;
  double best = 0;
  bool have_value = false;
  size_t active = m.rows.size();
  if (!integer) {
    auto sol = solve_lp(m.p, m.rows, seconds);
    status = sol.status;
    auto cert = certificate(m.p, m.rows, sol);
    if (cert.upper < upper) {
      upper = cert.upper;
      source = "exact rational LP certificate";
    }
    out["certificate"] = cert_dict(cert);
    if (sol.primal) {
      best = std::inner_product(m.p.begin(), m.p.end(), sol.y.begin(), 0.);
      have_value = true;
    }
  } else {
    std::set<int> chosen;
    bool extended = stage == "full" || stage == "enhanced" ||
                    stage.find("mixed") != std::string::npos;
    if (!extended)
      for (size_t r = 0; r < m.rows.size(); r++)
        chosen.insert(int(r));
    else {
      chosen.insert(0);
      for (size_t r = 0; r < m.rows.size(); r++) {
        int nz = 0;
        bool unit = true;
        for (I a : m.rows[r].w)
          if (a) {
            nz++;
            if (a != m.rows[r].b)
              unit = false;
          }
        if (nz <= 6 && unit)
          chosen.insert(int(r));
      }
      auto c =
          certified(m.p, m.rows, std::max(.001, std::min(5., seconds * .25)));
      if (c.upper < upper) {
        upper = c.upper;
        source = "exact rational LP certificate";
      }
      for (auto &[r, l] : c.multipliers)
        if (l.get_d() > 1e-9)
          chosen.insert(r);
      out["certificate"] = cert_dict(c);
    }
    while (now() < deadline) {
      Pool restricted;
      for (int r : chosen)
        restricted.push_back(m.rows[r]);
      auto sol = solve_lp(m.p, restricted, deadline - now(), true);
      rounds++;
      status = sol.status;
      require(status == 7 || status == 13 || status == 14 || status == 16,
              "Unexpected MIP status");
      if (std::isfinite(sol.mip_bound)) {
        double v = -sol.mip_bound;
        bool integral_profit =
            std::all_of(m.p.begin(), m.p.end(),
                        [](double p) { return std::floor(p) == p; });
        Q q = fraction(
            integral_profit
                ? std::ceil(v)
                : std::nextafter(v, std::numeric_limits<double>::infinity()));
        if (q < upper) {
          upper = q;
          source = "MIP global dual bound";
        }
      }
      if (!sol.primal)
        break;
      V x;
      bool valid = true;
      for (double v : sol.y) {
        double r = std::round(v);
        if (std::abs(v - r) > 1e-5 || r < 0 || r > 1)
          valid = false;
        x.push_back(I(r));
      }
      if (!valid)
        break;
      std::vector<std::pair<int, Q>> bad;
      for (size_t r = 0; r < m.rows.size(); r++) {
        B activity = 0;
        for (size_t j = 0; j < x.size(); j++)
          if (x[j])
            activity += big(m.rows[r].w[j]);
        if (activity > big(m.rows[r].b)) {
          require(!chosen.count(int(r)), "MIP violates active exact row");
          bad.push_back({int(r), rational(activity - big(m.rows[r].b),
                                          big(m.rows[r].b))});
        }
      }
      if (bad.empty()) {
        // A full-row feasible incumbent becomes an upper bound ONLY when
        // the restricted MIP has proved optimality. Keep solver provenance.
        if (status == 7) {
          Q exact_objective;
          for (size_t j = 0; j < x.size(); j++)
            if (x[j])
              exact_objective += fraction(m.p[j]);
          if (exact_objective < upper) {
            upper = exact_objective;
            source = "MIP optimum with exact row validation";
          }
        }
        best = std::inner_product(m.p.begin(), m.p.end(), x.begin(), 0.);
        have_value = true;
        break;
      }
      status = 13;
      std::stable_sort(bad.begin(), bad.end(),
                       [](auto &a, auto &b) { return a.second > b.second; });
      for (size_t i = 0; i < std::min(size_t(64), bad.size()); i++)
        chosen.insert(bad[i].first);
    }
    active = chosen.size();
  }
  bool integral = true;
  for (auto &i : m.items)
    if (std::floor(i.p) != i.p)
      integral = false;
  double ub;
  if (integer && integral) {
    B floor;
    mpz_fdiv_q(floor.get_mpz_t(), upper.get_num_mpz_t(), upper.get_den_mpz_t());
    ub = floor.get_d();
  } else
    ub = std::nextafter(upper.get_d(), std::numeric_limits<double>::infinity());
  require(!have_value ||
              ub >= best - std::max(1e-5,
                                    64 * std::abs(std::nextafter(ub, INFINITY) -
                                                  ub)),
          "Inconsistent primal and bound");
  out["upper_bound"] = ub;
  out["model_value"] = have_value ? py::cast(best) : py::none();
  out["status"] = status == 7 ? "Optimal" : "Time limit (upper bound)";
  out["seconds"] = now() - start;
  out["rows"] = m.rows.size();
  out["variables"] = m.p.size();
  out["metadata"] = m.meta;
  out["bound_source"] = source;
  out["solver"] = std::string("Native C++ / GMP / HiGHS ") + highs.version();
  out["solver_message"] = status_name(status);
  out["solver_time_limit"] = seconds;
  out["row_generation_rounds"] = rounds;
  out["active_rows"] = active;
  return out;
}
// Exact CP-SAT row preprocessing. Integer activities allow floor(b / gcd(w)).
// One orientation per item bounds activity by the sum of group maxima.
static py::tuple cp_rows(py::sequence csr, std::vector<int> owners) {
  auto rows = rows_from(csr);
  size_t n = py::cast<size_t>(csr[4]);
  require(owners.size() == n, "Owner dimension mismatch");
  int groups = 0;
  for (int i : owners) { require(i >= 0 && size_t(i) < n, "Invalid owner"); groups = std::max(groups, i + 1); }
  Pool kept;
  std::unordered_map<uint64_t, std::vector<size_t>> buckets;
  size_t trivial = 0, duplicate = 0;
  for (auto &row : rows) {
    I g = 0;
    for (I v : row.w) g = std::gcd(g, v);
    if (!g) { ++trivial; continue; }
    row.b /= g;
    V maxima(groups, 0);
    uint64_t hash = 1469598103934665603ULL;
    __int128 activity = 0;
    for (size_t j = 0; j < n; ++j) {
      row.w[j] /= g;
      activity += row.w[j];
      maxima[owners[j]] = std::max(maxima[owners[j]], row.w[j]);
      hash ^= uint64_t(row.w[j]); hash *= 1099511628211ULL;
    }
    require(activity < (__int128(1) << 60), "CP row activity overflow");
    __int128 group_max = 0;
    for (I v : maxima) group_max += v;
    if (group_max <= row.b) { ++trivial; continue; }
    bool found = false;
    auto &bucket = buckets[hash];
    for (size_t k : bucket) if (kept[k].w == row.w) {
      kept[k].b = std::min(kept[k].b, row.b);
      ++duplicate; found = true; break;
    }
    if (!found) { bucket.push_back(kept.size()); kept.push_back(std::move(row)); }
  }
  py::dict stats;
  stats["input_rows"] = rows.size(); stats["retained_rows"] = kept.size();
  stats["group_implied_rows"] = trivial; stats["duplicate_or_weaker_rows"] = duplicate;
  return py::make_tuple(csr_out(kept, n), stats);
}
PYBIND11_MODULE(_native_bounds, m) {
  m.def("cp_rows", &cp_rows);
  m.def("profile_start", []() {
    profiling = true;
    profile_data.clear();
    solve_records.clear();
  });
  m.def("profile_stop", []() {
    profiling = false;
    py::dict out;
    for (auto &[key, value] : profile_data) {
      py::dict t;
      t["seconds"] = value.seconds;
      t["calls"] = value.calls;
      out[py::str(key)] = t;
    }
    return out;
  });
  m.def("profile_records", []() {
    py::list out;
    for (auto &r : solve_records) {
      py::dict v;
      v["rows"] = r.rows;
      v["solver_rows"] = r.solver_rows;
      v["columns"] = r.columns;
      v["integer"] = r.integer;
      v["seconds"] = r.seconds;
      v["status"] = r.status;
      v["simplex_iterations"] = r.iterations;
      out.append(v);
    }
    return out;
  });
  m.def("orientations", [](Shape C, py::iterable items, bool rotate) {
    auto model = model_from(C, items);
    orientation_model(model, rotate);
    return py::make_tuple(model.owners, model.dims);
  });
  m.def("initialize", [](const std::string &p) { highs.init(p); });
  m.def("build", &build_api, py::arg("C"), py::arg("items"), py::arg("rotate"),
        py::arg("stage"), py::arg("families") = defaults,
        py::arg("seconds") = INFINITY);
  m.def("run", &run_api, py::arg("C"), py::arg("items"), py::arg("rotate"),
        py::arg("stage"), py::arg("integer"), py::arg("seconds"),
        py::arg("families") = defaults, py::arg("progress") = py::none());
  m.def("exact_volume", [](Shape C, py::iterable items) {
    auto m = model_from(C, items);
    auto r = exact_volume(C, m.items);
    return py::make_tuple(pybig(r.first), r.second);
  });
  m.def("axis", [](I C, V s, std::string family, bool data) {
    return pool_out(axis(C, s, family, data));
  });
  m.def("rawmaps", [](I C, V s, std::string family) {
    return pool_out(rawmaps(C, s, family));
  });
  m.def("tighten", &tighten);
  m.def("fs_map", [](I C, V s, int k) { return row_out(fs(C, s, k)); });
  m.def("ccm1_scales",
        [](I C, V s, Groups g) { return pool_out(ccm(C, s, g)); });
  m.def("cover_scales",
        [](I C, V s, Groups g, D p) { return pool_out(covers(C, s, g, p)); });
  m.def(
      "group_dp",
      [](I C, V s, V w, Groups g, int exclude, bool witness) -> py::object {
        auto r = group_dp(C, s, w, g, exclude, witness);
        if (witness)
          return py::make_tuple(r.values[C], r.pattern);
        return py::cast(r.values);
      },
      py::arg("C"), py::arg("s"), py::arg("w"), py::arg("groups"),
      py::arg("exclude") = -1, py::arg("witness") = false);
  m.def("lift",
        [](I C, V s, py::sequence seed, Groups g, std::vector<int> order,
           std::string label) -> py::object {
          auto r = lift(C, s, row_from(seed), g, order, label);
          return r.b ? py::object(row_out(r)) : py::none();
        });
  m.def("normalize",
        [](py::iterable w, py::object b, std::string label) -> py::object {
          std::vector<B> v;
          for (auto x : w)
            v.emplace_back(py::str(x).cast<std::string>());
          auto r = norm(v, B(py::str(b).cast<std::string>()), label);
          return r.b ? py::object(row_out(r)) : py::none();
        });
  m.def("frontier",
        [](py::iterable p) { return pool_out(frontier(pool_from(p))); });
  m.def(
      "optimize_axis",
      [](I C, V s, Groups g, D objective, int rounds) -> py::object {
        auto r = optimize_axis(C, s, g, objective, rounds);
        return r.b ? py::object(row_out(r)) : py::none();
      },
      py::arg("C"), py::arg("s"), py::arg("groups"), py::arg("objective"),
      py::arg("rounds") = 16);
  m.def(
      "separate_products",
      [](py::sequence pools, D y, int limit) {
        Pools p;
        for (int k = 0; k < 3; k++)
          p[k] = pool_from(pools[k]);
        return pool_out(separate(p, y, limit));
      },
      py::arg("pools"), py::arg("y"), py::arg("limit") = 256);
  m.def(
      "certified_lp",
      [](D p, py::sequence csr, double seconds) {
        auto rows = rows_from(csr);
        auto c = certified(p, rows, seconds);
        return py::make_tuple(pairq(c.upper), c.y, cert_dict(c));
      },
      py::arg("p"), py::arg("csr"), py::arg("seconds") = 5.);
  m.def(
      "strengthen",
      [](Shape C, py::iterable items, std::vector<int> owners,
         std::vector<Shape> dims, D p, py::sequence csr,
         std::vector<std::string> families, double seconds) {
        auto m = model_from(C, items);
        m.owners = owners;
        m.dims = dims;
        m.p = p;
        m.groups.resize(m.items.size());
        require(owners.size() == dims.size() && p.size() == dims.size(),
                "Mismatched model dimensions");
        for (size_t j = 0; j < owners.size(); j++) {
          require(owners[j] >= 0 && size_t(owners[j]) < m.items.size(),
                  "Bad owner");
          m.groups[owners[j]].push_back(int(j));
        }
        m.rows = rows_from(csr);
        auto meta = strengthen(m, families, now() + seconds);
        return py::make_tuple(csr_out(m.rows, p.size()), meta);
      },
      py::arg("C"), py::arg("items"), py::arg("owners"), py::arg("dims"),
      py::arg("p"), py::arg("csr"), py::arg("families") = defaults,
      py::arg("seconds") = INFINITY);
}
