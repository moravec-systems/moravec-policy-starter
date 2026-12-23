// A tiny test harness and a fake station for controller tests. No dependencies.
//
//   TEST(name) { ... CHECK(cond); CHECK_NEAR(a, b, tol); REQUIRE(cond); }
//   TEST_MAIN()
//
// FakeStation loads the controller library with dlopen, like the station's
// controller host, and drives it through the ABI with a 7-joint, 1-gripper arm.

#pragma once

#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "moravec_controller.h"

// ---------------------------------------------------------------- test harness

namespace harness {

struct Test {
  const char *name;
  std::function<void()> body;
};
inline std::vector<Test> &tests() {
  static std::vector<Test> all;
  return all;
}
inline int &failures() {
  static int n = 0;
  return n;
}
struct Add {
  Add(const char *name, std::function<void()> body) { tests().push_back({name, std::move(body)}); }
};

// Runs every test, or only those named on the command line.
inline int main(int argc, char **argv) {
  int ran = 0;
  for (const Test &t : tests()) {
    bool selected = argc <= 1;
    for (int i = 1; i < argc; ++i) selected = selected || t.name == std::string(argv[i]);
    if (!selected) continue;
    const int before = failures();
    t.body();
    ++ran;
    std::printf("%s %s\n", failures() == before ? "PASS" : "FAIL", t.name);
  }
  std::printf("%d tests, %d failed checks\n", ran, failures());
  return ran > 0 && failures() == 0 ? 0 : 1;
}

}  // namespace harness

#define HARNESS_CAT_(a, b) a##b
#define HARNESS_CAT(a, b) HARNESS_CAT_(a, b)
#define TEST(name)                                                            \
  static void HARNESS_CAT(test_, name)();                                     \
  static const harness::Add HARNESS_CAT(add_, name)(#name, HARNESS_CAT(test_, name)); \
  static void HARNESS_CAT(test_, name)()
#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++harness::failures();                                                     \
    }                                                                            \
  } while (0)
#define REQUIRE(cond)                                                              \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "%s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++harness::failures();                                                       \
      return;                                                                      \
    }                                                                              \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                 \
  do {                                                                                        \
    const double a_ = (a), b_ = (b);                                                          \
    if (!(std::fabs(a_ - b_) <= (tol))) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK_NEAR(%s, %s) failed: %.9g vs %.9g (tol %g)\n", __FILE__, \
                   __LINE__, #a, #b, a_, b_, static_cast<double>(tol));                      \
      ++harness::failures();                                                                  \
    }                                                                                         \
  } while (0)
#define TEST_MAIN() \
  int main(int argc, char **argv) { return harness::main(argc, argv); }

// ---------------------------------------------------------------- fake station

namespace harness {

// The controller's exported functions, looked up by name.
struct Controller {
  void *handle = nullptr;
  decltype(&mv_configure) configure = nullptr;
  decltype(&mv_activate) activate = nullptr;
  decltype(&mv_update) update = nullptr;
  decltype(&mv_deactivate) deactivate = nullptr;
  decltype(&mv_cleanup) cleanup = nullptr;
  decltype(&mv_last_error) last_error = nullptr;
  decltype(&mv_debug_names) debug_names = nullptr;
  decltype(&mv_debug_values) debug_values = nullptr;

  explicit Controller(const char *path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
    if (handle == nullptr) {
      std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
      return;
    }
    configure = get<decltype(configure)>("mv_configure");
    activate = get<decltype(activate)>("mv_activate");
    update = get<decltype(update)>("mv_update");
    deactivate = get<decltype(deactivate)>("mv_deactivate");
    cleanup = get<decltype(cleanup)>("mv_cleanup");
    last_error = get<decltype(last_error)>("mv_last_error");
    debug_names = get<decltype(debug_names)>("mv_debug_names");
    debug_values = get<decltype(debug_values)>("mv_debug_values");
  }
  template <typename Fn>
  Fn get(const char *name) {
    return reinterpret_cast<Fn>(dlsym(handle, name));
  }
};

#ifdef CONTROLLER_LIBRARY
inline Controller &controller() {
  static Controller c(CONTROLLER_LIBRARY);
  return c;
}
#endif

// A Franka Panda-like arm (the DROID embodiment): 7 joints and one gripper,
// with the arm's published joint position and velocity limits.
constexpr uint32_t kJoints = 7;
constexpr uint32_t kGrippers = 1;
constexpr uint32_t kDim = kJoints + kGrippers;
inline const char *const kArmNames[] = {"arm"};
inline const char *const kJointNames[kJoints] = {"joint1", "joint2", "joint3", "joint4",
                                                 "joint5", "joint6", "joint7"};
inline const uint32_t kJointArm[kJoints] = {0, 0, 0, 0, 0, 0, 0};
inline const double kLower[kJoints] = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973};
inline const double kUpper[kJoints] = {2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973};
inline const double kVelocity[kJoints] = {2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61};
inline const double kEffort[kJoints] = {87, 87, 87, 87, 12, 12, 12};
// A common ready pose for this arm.
inline const std::vector<double> kHome = {0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785};

// Steps the controller at 1 kHz. The station's position drives are assumed to
// track perfectly: the measured position is the last command.
struct FakeStation {
  static constexpr double kRate = 1000.0;
  static constexpr double kDt = 1.0 / kRate;

  Controller &lib;
  void *ctx = nullptr;
  mv_status configured = MV_ERROR;
  double time = 0.0;
  uint64_t steps = 0;
  std::vector<double> q = kHome, qd = std::vector<double>(kJoints, 0.0),
                      effort = std::vector<double>(kJoints, 0.0), grip = std::vector<double>(kGrippers, 0.0);
  std::vector<double> cmd = std::vector<double>(kJoints, 0.0), cmd_grip = std::vector<double>(kGrippers, 0.0);
  std::vector<mv_pose> ee = std::vector<mv_pose>(1, mv_pose{{0.3, 0.0, 0.5}, {1, 0, 0, 0}});
  std::vector<double> chunk;  // row-major, kDim columns
  mv_target target{MV_TARGET_NONE, 0, 0, nullptr, 0.0, 0.0, 0};

  FakeStation(Controller &l, const char *params, mv_command_kind kind = MV_COMMAND_JOINT_POSITION)
      : lib(l) {
    const mv_spec spec{MV_ABI_VERSION, "droid", 1, kArmNames, kJoints, kJointNames, kJointArm, kLower,
                       kUpper, kVelocity, kEffort, kGrippers, kRate, kind};
    configured = lib.configure(&spec, params, &ctx);
  }
  ~FakeStation() { lib.cleanup(ctx); }
  FakeStation(const FakeStation &) = delete;
  FakeStation &operator=(const FakeStation &) = delete;

  mv_state state() const {
    return {time, steps, q.data(), qd.data(), effort.data(), grip.data(), ee.data()};
  }
  mv_status activate() {
    const mv_state s = state();
    return lib.activate(ctx, &s);
  }
  // A new chunk from the policy, starting `delay` seconds from now.
  void send(const std::vector<std::vector<double>> &rows, double step_dt, double delay = 0.0,
            mv_target_kind kind = MV_TARGET_JOINT_POSITION) {
    chunk.clear();
    for (const auto &row : rows) chunk.insert(chunk.end(), row.begin(), row.end());
    target = {kind, static_cast<uint32_t>(rows.size()), static_cast<uint32_t>(rows.empty() ? 0 : rows[0].size()),
              chunk.data(), step_dt, time + delay, target.revision + 1};
  }
  mv_status step() {
    const mv_state s = state();
    mv_command out{cmd.data(), cmd_grip.data()};
    const mv_status status = lib.update(ctx, &s, &target, kDt, &out);
    if (status == MV_OK) {
      for (uint32_t j = 0; j < kJoints; ++j) {
        qd[j] = (cmd[j] - q[j]) / kDt;
        q[j] = cmd[j];
      }
      grip = cmd_grip;
    }
    time = static_cast<double>(++steps) * kDt;
    return status;
  }
  // Steps until `seconds` of sim time have passed; false on the first error.
  bool run(double seconds) {
    const double end = time + seconds - 1e-9;
    while (time < end)
      if (step() != MV_OK) return false;
    return true;
  }
  std::string error() const { return lib.last_error(ctx); }
};

// A row with every joint at `q` plus a gripper value.
inline std::vector<double> row(const std::vector<double> &q, double gripper) {
  std::vector<double> r = q;
  r.push_back(gripper);
  return r;
}

}  // namespace harness
