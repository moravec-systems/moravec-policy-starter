/*
 * moravec_controller.h: controller ABI, moravec.controller/v1.
 *
 * A controller is a shared library loaded into the station's real-time loop,
 * in its own process on an isolated core. The same build runs on simulated and
 * real stations. The lifecycle follows ros2_control:
 *
 *   mv_configure  once, after load; may allocate.
 *   mv_activate   at the start of every episode.
 *   mv_update     every control step; real time (see rules below).
 *   mv_deactivate at the end of every episode.
 *   mv_cleanup    once, before unload; frees everything mv_configure allocated.
 *
 * Real-time rules for mv_update: no allocation, no locks, no I/O or system
 * calls, no exceptions across the boundary, and return within the manifest's
 * budget_us. An overrun or crash switches the arm to the default controller,
 * holds it and marks the episode faulted.
 *
 * Every pointer passed in is owned by the station and valid only for the
 * duration of the call. Arrays follow the station spec's joint order.
 * Units: SI, radians; grippers 0 (open) to 1 (closed); quaternions (w, x, y, z).
 */
#ifndef MORAVEC_CONTROLLER_H
#define MORAVEC_CONTROLLER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MV_ABI_VERSION 1u

#if defined(_WIN32)
#define MV_EXPORT __declspec(dllexport)
#else
#define MV_EXPORT __attribute__((visibility("default")))
#endif

typedef enum mv_status {
  MV_OK = 0,
  MV_ERROR = 1, /* the station logs the controller's last error and falls back */
} mv_status;

typedef enum mv_command_kind {
  MV_COMMAND_JOINT_POSITION = 0, /* L3 */
  MV_COMMAND_JOINT_VELOCITY = 1, /* L3 */
  MV_COMMAND_JOINT_EFFORT = 2,   /* L4 */
} mv_command_kind;

typedef enum mv_target_kind {
  MV_TARGET_NONE = 0, /* no act received yet this episode: hold */
  MV_TARGET_JOINT_POSITION = 1,
  MV_TARGET_JOINT_VELOCITY = 2,
  MV_TARGET_EE_POSE = 3,  /* per arm: x, y, z, qw, qx, qy, qz, then gripper */
  MV_TARGET_EE_DELTA = 4, /* per arm: dx, dy, dz, rx, ry, rz (axis-angle), then gripper */
} mv_target_kind;

typedef struct mv_pose {
  double position[3];
  double orientation[4]; /* w, x, y, z */
} mv_pose;

/* Fixed for the life of the controller; passed to mv_configure. */
typedef struct mv_spec {
  uint32_t abi_version; /* MV_ABI_VERSION the station was built with */
  const char *embodiment;
  uint32_t arm_count;
  const char *const *arm_names;      /* [arm_count] */
  uint32_t joint_count;
  const char *const *joint_names;    /* [joint_count] */
  const uint32_t *joint_arm;         /* [joint_count] index into arm_names */
  const double *position_min;        /* [joint_count] */
  const double *position_max;        /* [joint_count] */
  const double *velocity_max;        /* [joint_count] */
  const double *effort_max;          /* [joint_count] */
  uint32_t gripper_count;            /* one per arm that has a gripper */
  double rate_hz;                    /* mv_update rate */
  mv_command_kind command_kind;      /* from the manifest */
} mv_spec;

/* Measured state at the start of a control step. */
typedef struct mv_state {
  double sim_time;                   /* seconds since reset */
  uint64_t step;                     /* control steps since reset */
  const double *joint_position;      /* [joint_count] */
  const double *joint_velocity;      /* [joint_count] */
  const double *joint_effort;        /* [joint_count] */
  const double *gripper;             /* [gripper_count] */
  const mv_pose *ee_poses;           /* [arm_count], each in its arm's base frame */
} mv_state;

/* The latest chunk from the policy. The controller sees every step with its
 * timing so it can interpolate between policy updates. */
typedef struct mv_target {
  mv_target_kind kind;
  uint32_t steps;                    /* rows in values */
  uint32_t dim;                      /* columns in values */
  const double *values;              /* [steps * dim], row-major */
  double step_dt;                    /* seconds between rows */
  double start_time;                 /* sim time of row 0 */
  uint64_t revision;                 /* increments every time a new act arrives */
} mv_target;

/* Written by mv_update. Buffers are allocated by the station. */
typedef struct mv_command {
  double *values;                    /* [joint_count], meaning set by command_kind */
  double *gripper;                   /* [gripper_count], 0 open to 1 closed */
} mv_command;

MV_EXPORT mv_status mv_configure(const mv_spec *spec, const char *params_yaml, void **ctx);
MV_EXPORT mv_status mv_activate(void *ctx, const mv_state *state);
MV_EXPORT mv_status mv_update(void *ctx, const mv_state *state, const mv_target *target,
                              double dt, mv_command *out);
MV_EXPORT void mv_deactivate(void *ctx);
MV_EXPORT void mv_cleanup(void *ctx);

/* Optional: a short description of the last error, for station logs.
 * Must point to memory owned by the controller and stay valid until the next call. */
MV_EXPORT const char *mv_last_error(void *ctx);

/* Optional, recommended: the MV_ABI_VERSION the controller was built against.
 * The station refuses a library whose version differs from its own; a library
 * without this symbol is loaded as version 1. Define it as
 *   MV_EXPORT uint32_t mv_abi_version(void) { return MV_ABI_VERSION; }   */
MV_EXPORT uint32_t mv_abi_version(void);

/* Optional debug output: named numbers the station records every step (for
 * example tracking error, IK residual, a gain schedule). Both symbols or
 * neither.
 *
 * mv_debug_names: called once, after a successful mv_configure (not real
 * time). Write up to `capacity` (at most MV_DEBUG_MAX_VALUES) pointers to
 * NUL-terminated names into `names` and return how many. Names are unique, at
 * most MV_DEBUG_NAME_MAX - 1 characters, lowercase words of [a-z0-9_] starting
 * with a letter, optionally grouped with dots ("ik.position_error"), and must
 * stay valid until mv_cleanup. The count is fixed for the controller's life;
 * the station refuses a controller whose names break these rules.
 *
 * mv_debug_values: called right after every mv_update that returned MV_OK,
 * under the same real-time rules and within the same budget_us. Write exactly
 * `count` doubles (the number mv_debug_names returned) into `values`, which
 * the station owns. Copy from state kept in ctx; do not allocate. */
#define MV_DEBUG_MAX_VALUES 64u
#define MV_DEBUG_NAME_MAX 32u

MV_EXPORT uint32_t mv_debug_names(void *ctx, const char **names, uint32_t capacity);
MV_EXPORT void mv_debug_values(void *ctx, double *values, uint32_t count);

#ifdef __cplusplus
}
#endif

#endif /* MORAVEC_CONTROLLER_H */
