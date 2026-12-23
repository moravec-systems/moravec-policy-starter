// Behaviour tests for smooth_joint_position, through its C ABI.
//
// A fake station (harness.hpp) loads the built library, feeds it action chunks
// at 1 kHz and checks the joint and gripper commands: interpolation, hold
// behaviour, the speed and position limits, and errors. Run one test with
//   ./controller_test <name>

#include <algorithm>
#include <cmath>
#include <string>

#include "harness.hpp"

using harness::controller;
using harness::FakeStation;
using harness::kHome;
using harness::kJoints;
using harness::kLower;
using harness::kUpper;
using harness::kVelocity;
using harness::row;

namespace {

constexpr double kDefaultScale = 0.5;    // velocity_scale default
constexpr double kDefaultMargin = 0.02;  // position_margin default

std::vector<double> home_plus(uint32_t joint, double offset) {
  std::vector<double> q = kHome;
  q[joint] += offset;
  return q;
}

bool contains(const std::string &text, const char *part) { return text.find(part) != std::string::npos; }

std::vector<double> debug_values(FakeStation &s) {
  std::vector<double> values(2);
  controller().debug_values(s.ctx, values.data(), 2);
  return values;
}

}  // namespace

TEST(holds_pose_before_first_chunk) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  s.grip = {0.3};
  REQUIRE(s.activate() == MV_OK);
  REQUIRE(s.run(0.5));  // target kind is MV_TARGET_NONE: no act yet
  for (uint32_t j = 0; j < kJoints; ++j) CHECK(s.cmd[j] == kHome[j]);
  CHECK(s.cmd_grip[0] == 0.3);
  CHECK(std::isnan(debug_values(s)[0]));
}

TEST(interpolates_rows_in_time) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);
  // Two rows 0.1 s apart: every joint +0.01 rad (0.1 rad/s, well under the
  // speed limit) while the gripper closes from 0 to 1.
  std::vector<double> end = kHome;
  for (double &q : end) q += 0.01;
  s.send({row(kHome, 0.0), row(end, 1.0)}, 0.1);
  REQUIRE(s.step() == MV_OK);
  // Each step evaluates the chunk at the end of that step: t = 1 ms, row 0.01.
  CHECK_NEAR(s.cmd[0], kHome[0] + 0.0001, 1e-12);
  REQUIRE(s.run(0.049));  // 50 steps: the last one evaluated t = 50 ms, row 0.5
  for (uint32_t j = 0; j < kJoints; ++j) CHECK_NEAR(s.cmd[j], kHome[j] + 0.005, 1e-12);
  CHECK_NEAR(s.cmd_grip[0], 0.5, 1e-12);
  CHECK_NEAR(debug_values(s)[0], 0.5, 1e-9);
  CHECK(debug_values(s)[1] == 0);  // no limit was involved
}

TEST(holds_first_and_last_rows_outside_the_chunk) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);
  // A chunk that starts 0.2 s from now and lasts 0.1 s.
  s.send({row(home_plus(0, 0.05), 0.0), row(home_plus(0, 0.1), 0.0)}, 0.1, 0.2);
  REQUIRE(s.run(0.15));  // before the chunk starts: track row 0
  CHECK_NEAR(s.cmd[0], kHome[0] + 0.05, 1e-12);
  REQUIRE(s.run(1.0));  // long after it ends: hold the last row
  CHECK_NEAR(s.cmd[0], kHome[0] + 0.1, 1e-12);
  CHECK_NEAR(debug_values(s)[0], 1.0, 0);
  REQUIRE(s.run(1.0));  // and keep holding it until a new chunk arrives
  CHECK_NEAR(s.cmd[0], kHome[0] + 0.1, 1e-12);
}

TEST(limits_speed) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);
  // Jump joint 1 by a full radian at once: the command ramps instead.
  s.send({row(home_plus(0, 1.0), 0.0)}, 0.1);
  const double max_step = kDefaultScale * kVelocity[0] * FakeStation::kDt;
  double previous = s.cmd[0] = kHome[0];
  for (int i = 0; i < 200; ++i) {
    REQUIRE(s.step() == MV_OK);
    CHECK(std::fabs(s.cmd[0] - previous) <= max_step + 1e-12);
    previous = s.cmd[0];
  }
  CHECK_NEAR(s.cmd[0], kHome[0] + 200 * max_step, 1e-9);
  CHECK(debug_values(s)[1] == 1);  // one joint limited this step
  for (uint32_t j = 1; j < kJoints; ++j) CHECK(s.cmd[j] == kHome[j]);
  REQUIRE(s.run(1.0));  // 1 rad at 1.0875 rad/s takes 0.92 s
  CHECK_NEAR(s.cmd[0], kHome[0] + 1.0, 1e-9);
  CHECK(debug_values(s)[1] == 0);

  // velocity_scale: 1.0 allows the joint's full velocity limit.
  FakeStation fast(controller(), "velocity_scale: 1.0");
  REQUIRE(fast.configured == MV_OK);
  REQUIRE(fast.activate() == MV_OK);
  fast.send({row(home_plus(0, 1.0), 0.0)}, 0.1);
  REQUIRE(fast.step() == MV_OK);
  CHECK_NEAR(fast.cmd[0] - kHome[0], kVelocity[0] * FakeStation::kDt, 1e-12);
}

TEST(respects_joint_limits) {
  for (const double margin : {kDefaultMargin, 0.1}) {
    FakeStation s(controller(), margin == kDefaultMargin ? "{}" : "position_margin: 0.1");
    REQUIRE(s.configured == MV_OK);
    REQUIRE(s.activate() == MV_OK);
    // Joint 1 beyond its upper limit, joint 4 above its (negative) upper limit,
    // joint 6 below its lower limit.
    std::vector<double> target = kHome;
    target[0] = 5.0;
    target[3] = 0.0;
    target[5] = -1.0;
    s.send({row(target, 0.0)}, 0.1);
    double highest = -1e9;
    for (int i = 0; i < 5000; ++i) {
      REQUIRE(s.step() == MV_OK);
      highest = std::max(highest, s.cmd[0]);
    }
    CHECK(highest <= kUpper[0] - margin);
    CHECK_NEAR(s.cmd[0], kUpper[0] - margin, 1e-12);
    CHECK_NEAR(s.cmd[3], kUpper[3] - margin, 1e-12);
    CHECK_NEAR(s.cmd[5], kLower[5] + margin, 1e-12);
    CHECK(debug_values(s)[1] == 3);  // still clamping three joints
  }
}

TEST(clamps_gripper) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);
  s.send({row(kHome, 1.7)}, 0.1);
  REQUIRE(s.step() == MV_OK);
  CHECK(s.cmd_grip[0] == 1.0);
  s.send({row(kHome, -0.3)}, 0.1);
  REQUIRE(s.step() == MV_OK);
  CHECK(s.cmd_grip[0] == 0.0);
}

TEST(new_chunk_replaces_old) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);
  s.send({row(home_plus(0, 0.05), 1.0)}, 0.1);
  REQUIRE(s.run(0.2));
  CHECK_NEAR(s.cmd[0], kHome[0] + 0.05, 1e-12);
  s.send({row(home_plus(0, -0.05), 0.0)}, 0.1);  // revision 2
  REQUIRE(s.run(0.2));
  CHECK_NEAR(s.cmd[0], kHome[0] - 0.05, 1e-12);
  CHECK(s.cmd_grip[0] == 0.0);
}

TEST(new_episode_holds_new_pose) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);
  s.send({row(home_plus(0, 0.05), 1.0)}, 0.1);
  REQUIRE(s.run(0.2));
  controller().deactivate(s.ctx);
  // The station resets the scene: a new pose, and no act yet.
  s.q = home_plus(1, 0.2);
  s.grip = {0.0};
  s.target = {MV_TARGET_NONE, 0, 0, nullptr, 0, 0, 0};
  REQUIRE(s.activate() == MV_OK);
  REQUIRE(s.run(0.1));
  for (uint32_t j = 0; j < kJoints; ++j) CHECK(s.cmd[j] == kHome[j] + (j == 1 ? 0.2 : 0.0));
  CHECK(s.cmd_grip[0] == 0.0);
}

TEST(rejects_bad_targets) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  REQUIRE(s.activate() == MV_OK);

  s.send({kHome}, 0.1);  // 7 columns: the gripper is missing
  CHECK(s.step() == MV_ERROR);
  CHECK(contains(s.error(), "wrong shape"));

  s.send({}, 0.1);  // no rows
  CHECK(s.step() == MV_ERROR);

  std::vector<double> bad = row(kHome, 0.0);
  bad[2] = std::nan("");
  s.send({row(kHome, 0.0), bad}, 0.1);
  CHECK(s.step() == MV_ERROR);
  CHECK(contains(s.error(), "NaN"));

  s.send({{0.4, 0.0, 0.3, 1, 0, 0, 0, 0.0}}, 0.1, 0.0, MV_TARGET_EE_POSE);
  CHECK(s.step() == MV_ERROR);
  CHECK(contains(s.error(), "joint_position targets only"));
}

TEST(rejects_bad_configuration) {
  {
    FakeStation s(controller(), "{}", MV_COMMAND_JOINT_EFFORT);
    CHECK(s.configured == MV_ERROR);
    CHECK(contains(s.error(), "command: joint_position"));
  }
  for (const char *params : {"velocity_scale: 0", "velocity_scale: 1.5", "velocity_scale: fast",
                             "position_margin: -0.1", "position_margin: 2", "velocity_scale: [1"}) {
    FakeStation s(controller(), params);
    CHECK(s.configured == MV_ERROR);
    if (!contains(s.error(), "params")) std::fprintf(stderr, "%s -> %s\n", params, s.error().c_str());
    CHECK(contains(s.error(), "params"));
  }
}

TEST(debug_output) {
  FakeStation s(controller(), "{}");
  REQUIRE(s.configured == MV_OK);
  const char *names[64] = {};
  REQUIRE(controller().debug_names(s.ctx, names, 64) == 2);
  CHECK(std::string(names[0]) == "target.row");
  CHECK(std::string(names[1]) == "clamped_joints");
  REQUIRE(controller().debug_names(s.ctx, names, 1) == 1);  // respects capacity
}

TEST_MAIN()
