# simulation.py
"""
Purpose:
    The temporal engine. It orchestrates the flow between the Optimizer, Dynamics, and Sensing modules.
Function:
    Uses jax.lax.scan to iterate through time. It performs the "Think-Move-Sense" loop.
TDD Goal:
    Check if the total energy at step N is always less than or equal to energy at step N-1
    (law of thermodynamics).
⚠️ Gotchas:
    Scan Carry: The carry in simulation_step must maintain a constant shape and type.
    Adding a new field to RobotState halfway through a simulation will crash the JAX tracer.
"""

import jax
import jax.numpy as jnp

from architecture import RobotState, WorldState, Config
from optimizer import optimize_controls, extract_first_control
from dynamics import kinematic_transition
from sensing import perform_sensor_pulse, update_belief_from_measurement
from fog import reveal_cells


def simulation_step(
    carry,
    _,
):
    """
    Execute one "Think → Move → Sense" tick of the Sensing Economy loop.

    This is the inner body of the jax.lax.scan call in run_simulation. It must
    be a pure function with a constant-shape, constant-dtype carry; any
    structural change to the carry between calls will crash the JAX tracer.

    The three-phase tick:
        1. THINK  — Call optimize_controls to produce an MPC control sequence
                    for the next cfg.horizon steps. Extract the first control
                    action. Decide (via the relaxed pulse variable) whether to
                    "pay" for a sensor pulse this step.
        2. MOVE   — Apply kinematic_transition to advance the robot's physical
                    state. Drain battery via integrate_energy. Accumulate
                    odometry via integrate_distance. Grow uncertainty via
                    propagate_covariance / propagate_model_drift.
        3. SENSE  — If the pulse variable exceeds the binary threshold, call
                    perform_sensor_pulse → update_belief_from_measurement →
                    reveal_cells, debiting pulse_energy_cost from the battery
                    and reducing the belief covariance.

    Args:
        carry: A tuple (RobotState, WorldState, Config). All three are treated
               as read-carry; only RobotState is mutated each step. WorldState
               and Config are constant across the scan and should ideally be
               closed over (passed as static args) to avoid re-tracing.
               Shape and dtype of every leaf must be identical on every call.
        _:     The scan index (xs element). Unused — pass jnp.arange(max_steps)
               as the xs argument in run_simulation and ignore this parameter.
               Named _ to signal intentional discard.

    Returns:
        tuple:
            new_carry  : Updated (RobotState, WorldState, Config) where only
                         RobotState fields have changed. Must have identical
                         structure to `carry`.
            step_record: A pytree of per-step diagnostics (battery level,
                         uncertainty trace, pulse fired bool, position) stacked
                         by scan into shape (max_steps, ...). Used downstream
                         by analytics.mission_summary.

    TDD notes:
        - Assert new_carry[0].battery <= carry[0].battery on every step
          (energy is never created).
        - Assert that when pulse fires, new_carry[0].battery drops by exactly
          cfg.pulse_energy_cost (within float32 epsilon).
        - Assert that when no pulse fires, battery drops by exactly
          cfg.drive_energy_cost * ||velocity|| (or the idle cost if stationary).
        - Assert that the covariance trace is strictly smaller after a pulse step
          than before (sensing reduces uncertainty).
        - Assert that fog_grid has strictly more revealed cells after a pulse
          step (reveal_cells was called).
        - Trace-shape test: call jax.make_jaxpr(simulation_step)(carry, 0) and
          assert no Python-level control flow appears in the jaxpr — all
          branching (pulse vs no-pulse) must use jax.lax.cond.

    ⚠️  Gotchas:
        - All branching on the pulse variable MUST use jax.lax.cond, never
          Python if/else. A Python conditional on a traced value will either
          raise a ConcretizationTypeError or silently always take one branch
          during tracing, producing wrong behaviour at runtime.
        - The WorldState fog_grid is technically mutated by reveal_cells. If
          WorldState is immutable (frozen dataclass), you must return a new
          WorldState in the carry with the updated grid — do not attempt
          in-place mutation.
        - Config should be passed as a static argument to scan (via
          functools.partial or a closure) rather than inside the carry. If it
          lives in the carry, JAX will trace through every scalar field as a
          dynamic value, bloating compile time with no benefit.
        - The proprioceptive_safe_mode override in dynamics.py should fire
          before optimize_controls if the nearest rangefinder reading (rf_front,
          rf_left_diag, rf_right_diag from car.xml) is below a hard safety
          threshold. This pre-emption must happen inside the scan body, which
          means safe-mode detection must also be jit-compatible (no Python
          conditionals on sensor values).
        - step_record must pre-allocate fixed-size arrays. Appending to a
          Python list inside scan is impossible; every output field must have
          a known shape before tracing begins.
    """
    ...


def run_simulation(
    initial_state: RobotState,
    world: WorldState,
    cfg: Config,
):
    """
    Execute the full mission from initial_state until terminal condition or max_steps.

    Wraps simulation_step in a jax.lax.scan over cfg.max_steps timesteps,
    collects per-step diagnostics, checks for terminal conditions, and writes
    the results to a persistent store for analytics.mission_summary to consume.

    The scan pattern:
        final_carry, step_records = jax.lax.scan(
            simulation_step,
            init=(initial_state, world, cfg),
            xs=jnp.arange(cfg.max_steps),
        )

    Because jax.lax.scan always runs for exactly max_steps iterations (it cannot
    break early), terminal conditions are handled by zeroing out controls and
    costs once mission_terminated returns True, rather than short-circuiting
    the loop. The analytics layer reads the step index at which termination
    fired from the step_records.

    Args:
        initial_state: RobotState at t=0, produced by mission.initialize_robot.
                       Must be a fully concrete JAX pytree (no Python scalars).
        world:         WorldState at t=0, produced by mission.initialize_world.
                       Contains the fog grid, obstacle list, and goal position.
        cfg:           Immutable Config. Fields consumed here:
                       - cfg.max_steps        : total scan iterations.
                       - cfg.dt               : timestep in seconds (passed to
                                                kinematic_transition).
                       - cfg.rollout_population: if > 1, vmap this function over
                                                a batch of initial states for
                                                parallel mission evaluation.

    Returns:
        None (side-effectful in that it writes step_records to a results store).
        Consider refactoring to return step_records directly for testability —
        see Gotchas below.

    TDD notes:
        - Smoke test: run with cfg.max_steps=4, cfg.map_size=8,
          cfg.rollout_population=1 and assert completion without error.
        - Assert len(step_records) == cfg.max_steps (scan never drops steps).
        - Assert step_records['battery'][0] == cfg.battery_capacity.
        - Assert step_records['battery'] is monotonically non-increasing.
        - Assert that after the terminal step, controls are zeroed (robot is
          frozen) rather than continuing to move.
        - Assert that step_records['fog_revealed_fraction'] is non-decreasing
          (fog is never re-applied once cleared).
        - Vmap test: run with rollout_population=4, four distinct initial states,
          and assert the returned records have batch dimension 4 with no
          cross-contamination between trajectories.

    ⚠️  Gotchas:
        - lax.scan cannot break early. If your terminal logic just returns the
          carry unchanged, the MPC still re-optimizes for cfg.max_steps −
          terminal_step iterations, burning significant compile and runtime.
          Use a "terminated" boolean flag in the carry to gate all computation
          behind jax.lax.cond once fired.
        - The function currently returns None and presumably writes results via
          a side effect (global dict, file, etc.). This makes unit testing
          difficult — you cannot assert on outputs directly. Prefer returning
          step_records and let main.py pass them to mission_summary.
        - If vmapping over rollout_population, every element of initial_state
          and world must have a leading batch dimension. Config must remain
          unbatched (use vmap's in_axes=(0, 0, None) pattern).
        - Compile time for jax.lax.scan scales with cfg.horizon (the MPC
          unroll inside each scan step). With horizon=32 and max_steps=4096
          this can take tens of seconds on first call — use a warm-up call
          with dummy inputs in tests, or mark compile-heavy tests with a
          slow marker and exclude from the fast test suite.
        - XLA memory: scan stacks all step_records into a (max_steps, ...)
          tensor on device. At max_steps=4096 with float32, this is
          manageable, but adding high-dimensional per-step outputs (e.g.
          the full fog grid at every step) will OOM a GPU quickly.
    """
    ...