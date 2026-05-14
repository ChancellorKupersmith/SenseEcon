# mission.py
"""
Purpose:
    Handles the initialization and termination logic of a specific scenario.
Function:
    Seeds the environment and defines "Mission Success" (e.g., reaching a goal) vs.
    "Mission Failure" (e.g., battery depletion).
TDD Goal:
    Verify mission_terminated returns True when the robot is within a specific
    ε-distance of the goal or when battery <= 0.
⚠️ Gotchas:
    PRNG Keys: In a JAX environment, initialization functions should ideally accept
    a jax.random.PRNGKey. Using global random calls will break reproducibility.
"""

import jax.numpy as jnp

from architecture import (
    Config,
    RobotState,
    BeliefState,
    WorldState,
)


def initialize_world(cfg: Config) -> WorldState:
    """
    Construct the initial WorldState for a mission from the given configuration.

    Responsibilities:
        - Allocate the fog-of-war bitmap of shape (cfg.map_size, cfg.map_size),
          fully occluded (all cells = 1 / True) at t=0.
        - Place static obstacles in world-frame coordinates consistent with the
          MuJoCo XML geometry (the three obstacles defined in car.xml: red box at
          [1, 0], green box at [-1, 1], blue cylinder at [0.5, -0.8]).
        - Sample or assign the mission goal position (delegating to
          sample_random_goal when stochastic goals are desired).
        - Record the total obstacle count and map metadata needed by the
          pulse-reveal logic in simulation.py.

    Args:
        cfg: Immutable configuration dataclass. Relevant fields:
            - cfg.map_size   : side length of the square fog-of-war grid (pixels).
            - cfg.pulse_radius: reveal radius in world-frame meters; must be
                               converted to grid cells during fog updates.

    Returns:
        WorldState: A fully initialized, JAX-compatible struct containing at
        minimum the fog bitmap, obstacle list, and goal position. All arrays
        should be jnp arrays so the struct passes cleanly through jit boundaries.

    TDD notes:
        - Assert returned fog bitmap has shape (cfg.map_size, cfg.map_size) and
          all values are 1 (fully occluded).
        - Assert the goal position lies within world bounds (not inside an
          obstacle footprint).
        - Snapshot-test the obstacle list against the three geometries in
          car.xml to catch accidental drift between XML and Python.
        - Pass two identical Config instances and assert the returned WorldStates
          are value-equal (determinism check — requires a fixed PRNG key in cfg).

    ⚠️  Gotchas:
        - Coordinate systems: MuJoCo world-frame uses meters; the fog grid uses
          integer cell indices. The mapping (world_pos → grid_cell) must be
          consistent here and in every fog-update call, or revealed cells will
          appear in the wrong location.
        - If cfg carries no PRNG key, this function will be non-deterministic
          whenever sample_random_goal uses jax.random. Add a key field to Config
          or accept it as an explicit parameter before parallelising across
          rollout_population workers.
        - Obstacle geometries are hard-coded to match car.xml. If the XML is
          updated (e.g. obstacle positions or sizes change), this function must
          be updated in lock-step — there is no runtime validation linking them.
    """
    ...


def initialize_robot(cfg: Config) -> RobotState:
    """
    Construct the initial RobotState for the beginning of a mission.

    Responsibilities:
        - Set the robot's starting pose (position + heading) in world-frame
          coordinates, typically the origin [0, 0] with heading 0.
        - Initialise linear and angular velocity to zero.
        - Set battery level to cfg.battery_capacity (full charge).
        - Construct an initial BeliefState with maximum uncertainty covariance
          (the robot has no sensor history yet) and a prior world-model centred
          on the start pose.
        - Zero-initialise odometry accumulators (left/right encoder counts) that
          the Reactive Floor uses for proprioceptive dead-reckoning.

    Args:
        cfg: Immutable configuration dataclass. Relevant fields:
            - cfg.battery_capacity : initial battery level in abstract energy units.
            - cfg.process_noise    : used to seed the initial belief covariance
                                     diagonal (σ² = process_noise at t=0).

    Returns:
        RobotState: A JAX-compatible struct ready to be passed to run_simulation.
        The struct must be fully concrete (no Python scalars or NumPy arrays)
        to avoid tracing errors under jax.jit.

    TDD notes:
        - Assert state.battery == cfg.battery_capacity exactly (no rounding).
        - Assert pose is at the origin and velocity is the zero vector.
        - Assert the initial belief covariance is positive-definite (all
          eigenvalues > 0); a diagonal seeded from process_noise satisfies this,
          but verify it explicitly.
        - Assert all array dtypes are float32 (or the project-wide default);
          mixed dtypes will cause silent precision loss inside JAX.

    ⚠️  Gotchas:
        - BeliefState covariance initialisation matters more than it looks.
          Starting with a zero covariance matrix (perfect certainty) means the
          MPC will never trigger an early sensing pulse, making the first N steps
          of every run artificially "blind" in a non-physical way.
        - Encoder counts are continuous joint positions in MuJoCo (see
          left_encoder / right_encoder sensors in car.xml), not discrete ticks.
          If you later implement odometry, ensure the accumulation arithmetic
          matches the joint type (hinge, not slide).
        - This function sets the starting position. If multiple missions share a
          world, placing the robot inside an obstacle footprint at initialisation
          will produce degenerate collision behaviour from step 0. Add a
          bounds-check assertion.
    """
    ...


def sample_random_goal(cfg: Config) -> jnp.ndarray:
    """
    Sample a uniformly random goal position in the navigable world space.

    The goal is the spatial target the robot must reach to satisfy the
    "Mission Success" terminal condition. It must not coincide with the robot's
    start position, lie outside world bounds, or overlap with any static obstacle.

    Args:
        cfg: Immutable configuration dataclass. Relevant fields:
            - cfg.map_size   : defines the navigable bounding box
                               (world units = map_size * cell_size_metres).

    Returns:
        jnp.ndarray: Shape (2,), dtype float32. World-frame [x, y] coordinates
        of the sampled goal. The z-coordinate is omitted; the ground plane is
        assumed flat and the goal is always at z=0 in world-frame.

    TDD notes:
        - Seed with a fixed PRNGKey and assert the output is deterministic across
          multiple calls (idempotent given the same key).
        - Assert the returned coordinates lie strictly within
          [−map_size/2, map_size/2] × [−map_size/2, map_size/2].
        - Assert the goal does not fall inside any of the three obstacle
          footprints from car.xml (parametric bounding-box check per obstacle).
        - Sample 1 000 goals with random keys and assert none overlap an
          obstacle — coverage test for the rejection-sampling logic.
        - Assert the Euclidean distance from origin to goal is > ε (e.g. 0.5 m)
          so the mission requires non-trivial navigation.

    ⚠️  Gotchas:
        - This function MUST accept (or derive) a jax.random.PRNGKey to be safe
          under jax.jit and vmap. Using Python's random or NumPy's global RNG
          will produce the same goal for every parallel rollout in a
          rollout_population batch — a catastrophic but silent error.
        - Rejection sampling (resample if goal is inside obstacle) can loop
          forever if the navigable fraction of the map is very small. Cap
          retries and raise a descriptive error if exhausted.
        - The coordinate system here must exactly match the one in
          initialize_world; an off-by-one in the map_size → metres conversion
          will place goals just outside the navigable area.
        - If the goal is later used in a jit-compiled distance check, ensure it
          is a static jnp array, not a traced value, to avoid shape-inference
          issues at compile time.
    """
    ...


def mission_terminated(
    state: RobotState,
    world: WorldState,
    cfg: Config,
) -> bool:
    """
    Determine whether the current mission has reached a terminal condition.

    Terminal conditions (either is sufficient):
        SUCCESS — The robot's position is within ε of the goal:
                  ||state.pos − world.goal|| < cfg.goal_epsilon
        FAILURE — The robot's battery is fully depleted:
                  state.battery <= 0.0

    This function is the single authoritative gate that the simulation loop
    queries each step. It must be pure and side-effect-free so it can be safely
    called inside a jax.lax.while_loop or jax.lax.scan body.

    Args:
        state: Current RobotState. Must contain at minimum:
               - state.pos     : jnp.ndarray shape (2,), world-frame [x, y].
               - state.battery : scalar float, remaining energy units.
        world: Current WorldState. Must contain at minimum:
               - world.goal    : jnp.ndarray shape (2,), world-frame [x, y].
        cfg:   Immutable configuration dataclass. Relevant fields:
               - cfg.goal_epsilon : success radius in metres. Should be tuned to
                                    be at least 2× the robot chassis half-width
                                    (~0.1 m from car.xml mesh scale) to avoid
                                    success never triggering due to quantisation.

    Returns:
        bool: True if either terminal condition is met, False otherwise.
        Note: Under jax.jit this will be a traced boolean (jnp.bool_). Callers
        using Python control flow (if mission_terminated(...)) must call outside
        a jit boundary or use jax.lax.cond internally.

    TDD notes:
        - Test SUCCESS path: place state.pos == world.goal → assert True.
        - Test SUCCESS boundary: place state.pos exactly cfg.goal_epsilon − δ
          from goal → assert True; place at cfg.goal_epsilon + δ → assert False.
        - Test FAILURE path: set state.battery = 0.0 → assert True;
          set state.battery = -1.0 → assert True (handle negative gracefully).
        - Test nominal path: robot far from goal, battery = 500.0 → assert False.
        - Test simultaneous conditions (at goal AND battery = 0) → assert True
          (short-circuit OR, result is still True).
        - Parametrise over several cfg.goal_epsilon values to ensure the
          threshold comparison is strict (< not <=) or document the chosen
          convention and test it explicitly.

    ⚠️  Gotchas:
        - Floating-point equality: never test state.battery == 0.0 directly;
          energy accounting via repeated subtraction will undershoot to small
          negatives. Use state.battery <= 0.0.
        - goal_epsilon must account for the robot's physical footprint. The
          front of the chassis extends ~0.1 m ahead of the centre of mass
          (see rf_front site at pos=".1 0 .01" in car.xml). If goal_epsilon
          is smaller than this, the robot can visually reach the goal without
          triggering success.
        - If state.pos is 3-D (x, y, z) and world.goal is 2-D (x, y), the
          distance computation will silently use z=0 for the goal — this is
          probably correct for a flat-floor mission but should be documented
          and asserted, not assumed.
        - Inside a jax.lax.while_loop the return must be a scalar jnp.bool_,
          not a Python bool. Mixed usage (calling this function both inside and
          outside jit) is a common source of tracing errors.
        - If cfg.goal_epsilon is not defined on Config yet, add it before wiring
          this function into the simulation loop — a missing attribute will raise
          at runtime, not at import time.
    """
    ...