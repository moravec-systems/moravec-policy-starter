// smooth_joint_position: an example Moravec controller (moravec.controller/v1).
//
// The policy sends action chunks of joint positions, a few times a second. The
// station calls mv_update at the control rate (rate_hz in the manifest, e.g.
// 1 kHz) and this controller turns the latest chunk into one joint position
// command per step:
//
//   chunk rows ──► interpolate in time ──► clamp to joint limits ──► limit speed ──► command
//
// The station's joint position drives (the simulator's actuators, or the
// robot's own servo loop) then track that command. This is an L3 controller:
// it commands joint positions, not torques.
//
// Safety clamps, applied every step, in this order:
//   1. Non-finite targets (NaN, inf) are rejected with MV_ERROR. The station
//      then switches the arm to its default controller, holds it and marks
//      the episode faulted, which is the right outcome for a broken policy.
//   2. Positions are clamped to each joint's limits, shrunk by
//      `position_margin` so the arm never drives into a hard stop.
//   3. Each step moves at most velocity_scale * velocity_max * dt from the
//      previous command, so a jump in the target becomes a ramp.
//   4. Gripper values are clamped to 0 (open) .. 1 (closed).
//
// Hold behaviour: before the first chunk of an episode the controller holds
// the position measured at activation; before a chunk starts it tracks row 0,
// and after a chunk ends it holds the last row until a new chunk arrives.
//
// Params (the manifest's `params`, all optional):
//   velocity_scale: 0.5     fraction of each joint's velocity limit, (0, 1]
//   position_margin: 0.02   radians kept clear of each joint limit, >= 0
//
// Debug values, recorded by the station every step:
//   target.row        where in the chunk this step tracked: row index plus fraction
//                     (NaN while there is no chunk)
//   clamped_joints    how many joints a limit changed this step
//
// Real-time rules for mv_update and mv_debug_values: no allocation, no locks,
// no I/O or system calls, no exceptions, and return within budget_us. Every
// buffer used there is allocated once, in mv_configure.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <new>
#include <vector>

#include "moravec_controller.h"
#include "moravec_params.hpp"

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Debug value names. They must stay valid until mv_cleanup, so they are static.
const char *const kDebugNames[] = {"target.row", "clamped_joints"};
constexpr uint32_t kDebugCount = sizeof kDebugNames / sizeof kDebugNames[0];

struct Controller {
  // Fixed in mv_configure.
  uint32_t joints = 0;
  uint32_t grippers = 0;
  double rate_hz = 0;
  std::vector<double> hard_lower, hard_upper;  // the station's joint limits
  std::vector<double> soft_lower, soft_upper;  // shrunk by position_margin
  std::vector<double> max_speed;               // velocity_scale * velocity_max, rad/s

  // Changes every step. `command` is both the output and the reference the
  // speed limit is measured from: following the previous command, rather than
  // the measured position, keeps the output smooth when the drives lag.
  std::vector<double> command;  // [joints]
  std::vector<double> gripper;  // [grippers]

  // Debug values from the last mv_update.
  double target_row = kNaN;
  double clamped_joints = 0;

  char error[256] = "";
};

mv_status fail(Controller &c, const char *message) {
  std::snprintf(c.error, sizeof c.error, "%s", message);
  return MV_ERROR;
}

// Reads the spec and params. Separate from mv_configure so that every
// exception (bad params, allocation failure) is caught in one place: an
// exception must never cross the C ABI.
mv_status configure(Controller &c, const mv_spec &spec, const char *params_yaml) {
  if (spec.abi_version != MV_ABI_VERSION) return fail(c, "controller ABI version mismatch");
  if (spec.command_kind != MV_COMMAND_JOINT_POSITION)
    return fail(c, "smooth_joint_position commands joint positions; set command: joint_position");
  if (spec.joint_count == 0) return fail(c, "the station reported no joints");
  if (!(spec.rate_hz > 0)) return fail(c, "rate_hz must be positive");

  const moravec::Params params = moravec::Params::parse(params_yaml);
  const double velocity_scale = params.number("velocity_scale", 0.5);
  const double margin = params.number("position_margin", 0.02);
  if (!(velocity_scale > 0 && velocity_scale <= 1)) return fail(c, "params: velocity_scale must be in (0, 1]");
  if (!(margin >= 0)) return fail(c, "params: position_margin must be >= 0");

  c.joints = spec.joint_count;
  c.grippers = spec.gripper_count;
  c.rate_hz = spec.rate_hz;
  c.hard_lower.assign(spec.position_min, spec.position_min + c.joints);
  c.hard_upper.assign(spec.position_max, spec.position_max + c.joints);
  c.soft_lower.resize(c.joints);
  c.soft_upper.resize(c.joints);
  c.max_speed.resize(c.joints);
  for (uint32_t j = 0; j < c.joints; ++j) {
    const double lo = c.hard_lower[j], hi = c.hard_upper[j], vmax = spec.velocity_max[j];
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) return fail(c, "the station reported invalid joint limits");
    if (!(vmax > 0) || !std::isfinite(vmax)) return fail(c, "the station reported an invalid velocity limit");
    if (2 * margin >= hi - lo) return fail(c, "params: position_margin is wider than a joint's range");
    c.soft_lower[j] = lo + margin;
    c.soft_upper[j] = hi - margin;
    c.max_speed[j] = velocity_scale * vmax;
  }
  // Allocate the per-step buffers now; mv_update must not allocate.
  c.command.assign(c.joints, 0.0);
  c.gripper.assign(c.grippers, 0.0);
  return MV_OK;
}

}  // namespace

extern "C" {

// Lets the station check that this library was built against its ABI.
MV_EXPORT uint32_t mv_abi_version(void) { return MV_ABI_VERSION; }

// Called once after the library is loaded; allocating is allowed here.
MV_EXPORT mv_status mv_configure(const mv_spec *spec, const char *params_yaml, void **ctx) {
  auto *c = new (std::nothrow) Controller();
  *ctx = c;  // set even on failure, so mv_last_error and mv_cleanup work
  if (c == nullptr) return MV_ERROR;
  try {
    return configure(*c, *spec, params_yaml);
  } catch (const moravec::ParamsError &e) {
    std::snprintf(c->error, sizeof c->error, "params: %s", e.what());
  } catch (const std::exception &e) {
    std::snprintf(c->error, sizeof c->error, "configure failed: %s", e.what());
  } catch (...) {
    std::snprintf(c->error, sizeof c->error, "configure failed");
  }
  return MV_ERROR;
}

// Called at the start of every episode: hold where the arm is.
MV_EXPORT mv_status mv_activate(void *ctx, const mv_state *state) {
  auto &c = *static_cast<Controller *>(ctx);
  std::copy(state->joint_position, state->joint_position + c.joints, c.command.begin());
  std::copy(state->gripper, state->gripper + c.grippers, c.gripper.begin());
  c.target_row = kNaN;
  c.clamped_joints = 0;
  return MV_OK;
}

// Called every control step. Real time: no allocation, locks, I/O or exceptions.
MV_EXPORT mv_status mv_update(void *ctx, const mv_state *state, const mv_target *target, double dt,
                              mv_command *out) {
  auto &c = *static_cast<Controller *>(ctx);
  const mv_target &t = *target;
  if (!(dt > 0) || !std::isfinite(dt)) dt = 1.0 / c.rate_hz;

  if (t.kind == MV_TARGET_NONE) {
    // No chunk yet this episode: hold the pose from mv_activate exactly, even
    // if it sits inside the margin, so the arm never moves on its own.
    c.target_row = kNaN;
    c.clamped_joints = 0;
  } else if (t.kind == MV_TARGET_JOINT_POSITION) {
    // Each row is [joint positions..., gripper values...].
    if (t.steps == 0 || t.values == nullptr || t.dim != c.joints + c.grippers)
      return fail(c, "joint_position target has the wrong shape (expected joints + grippers columns)");

    // Row k is the target at start_time + k * step_dt. Evaluate the chunk at
    // the end of the coming step, between rows `from` and `to`. Clamping x to
    // [0, last row] is what holds row 0 before the chunk starts and the last
    // row after it ends, until the policy sends a new chunk.
    double x = t.step_dt > 0 ? (state->sim_time + dt - t.start_time) / t.step_dt : 0.0;
    x = std::clamp(x, 0.0, static_cast<double>(t.steps - 1));
    const auto k = static_cast<uint32_t>(x);
    const double frac = x - k;
    const double *from = t.values + static_cast<size_t>(k) * t.dim;
    const double *to = k + 1 < t.steps ? from + t.dim : from;

    // Safety clamp 1: refuse non-finite targets instead of guessing.
    for (uint32_t i = 0; i < t.dim; ++i) {
      if (!std::isfinite(from[i]) || !std::isfinite(to[i])) return fail(c, "target contains NaN or inf");
    }

    uint32_t clamped = 0;
    for (uint32_t j = 0; j < c.joints; ++j) {
      const double desired = from[j] + frac * (to[j] - from[j]);
      // Safety clamp 2: stay inside the joint limits, minus the margin.
      const double inside = std::clamp(desired, c.soft_lower[j], c.soft_upper[j]);
      // Safety clamp 3: move at most max_speed * dt from the previous command.
      const double max_step = c.max_speed[j] * dt;
      const double wanted = inside - c.command[j];
      const double step = std::clamp(wanted, -max_step, max_step);
      // The hard limits have the last word (the activation pose may sit in the margin).
      const double next = std::clamp(c.command[j] + step, c.hard_lower[j], c.hard_upper[j]);
      if (inside != desired || step != wanted || next != c.command[j] + step) ++clamped;
      c.command[j] = next;
    }
    // Safety clamp 4: grippers stay in 0 (open) .. 1 (closed).
    for (uint32_t g = 0; g < c.grippers; ++g) {
      const double a = from[c.joints + g], b = to[c.joints + g];
      c.gripper[g] = std::clamp(a + frac * (b - a), 0.0, 1.0);
    }
    c.target_row = x;
    c.clamped_joints = clamped;
  } else {
    // The manifest's `accepts` tells the station which kinds to send; this
    // catches a mismatch between the manifest and the code.
    return fail(c, "smooth_joint_position follows joint_position targets only");
  }

  std::copy(c.command.begin(), c.command.end(), out->values);
  std::copy(c.gripper.begin(), c.gripper.end(), out->gripper);
  return MV_OK;
}

// Called at the end of every episode. Nothing to release: buffers are reused.
MV_EXPORT void mv_deactivate(void *ctx) { (void)ctx; }

// Called once before the library is unloaded.
MV_EXPORT void mv_cleanup(void *ctx) { delete static_cast<Controller *>(ctx); }

// Shown in station logs when a call returns MV_ERROR.
MV_EXPORT const char *mv_last_error(void *ctx) {
  return ctx != nullptr ? static_cast<Controller *>(ctx)->error : "out of memory";
}

// Optional debug output (export both functions or neither).
MV_EXPORT uint32_t mv_debug_names(void *ctx, const char **names, uint32_t capacity) {
  (void)ctx;
  const uint32_t n = std::min(capacity, kDebugCount);
  for (uint32_t i = 0; i < n; ++i) names[i] = kDebugNames[i];
  return n;
}

MV_EXPORT void mv_debug_values(void *ctx, double *values, uint32_t count) {
  const auto &c = *static_cast<const Controller *>(ctx);
  const double all[kDebugCount] = {c.target_row, c.clamped_joints};
  for (uint32_t i = 0; i < count && i < kDebugCount; ++i) values[i] = all[i];
}

}  // extern "C"
