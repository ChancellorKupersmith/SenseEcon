# dynamics.py
"""
Purpose:
    The physical and metabolic model of the robot.
Function:
    Calculates the next kinematic state and the "proprioceptive safe mode"
    (stability without external sensors).
TDD Goal:
    Assert that moving at higher throttle consumes exponentially or linearly more
    battery than idling.
⚠️ Gotchas:
    Drift Accumulation: Ensure propagate_model_drift actually increases uncertainty
    over time. If uncertainty doesn't grow, the robot will never "choose" to sense.
"""

import jax.numpy as jnp

from architecture import RobotState, BeliefState, Control, Config


def kinematic_transition(
    state: RobotState,
    control: Control,
    cfg: Config,
) -> RobotState:
    """
    Apply a differential-drive kinematic model to advance the robot's pose by
    one timestep cfg.dt.

    Implements the standard unicycle / differential-drive equations:
        x'     = x + v * cos(θ) * dt
        y'     = y + v * sin(θ) * dt
        θ'     = θ + ω * dt
        v, ω   = f(control.forward, control.turn)

    where the mapping from (forward, turn) actuator commands to (v, ω) is
    derived from the tendon coupling in car.xml:
        left_wheel_vel  = forward − turn   (coef .5 each, net sign from tendon)
        right_wheel_vel = forward + turn
        v = wheel_radius * (left + right) / 2
        ω = wheel_radius * (right − left) / wheel_base

    The wheel geometry from car.xml:
        wheel radius   ≈ 0.03 m  (geom size=".03 .01")
        wheel base     ≈ 0.12 m  (left wheel at y=0.06, right at y=-0.06)

    Args:
        state:   Current RobotState. Used fields: pos (x, y), heading θ,
                 velocity (v, ω). All other fields are passed through unchanged.
        control: Control struct with forward ∈ [-1, 1] and turn ∈ [-1, 1],
                 already clamped by extract_first_control.
        cfg:     Config. Used field: cfg.dt (timestep in seconds).

    Returns:
        RobotState: New state with updated pos, heading, and velocity.
                    Battery and covariance fields are NOT updated here —
                    they are handled by integrate_energy and
                    propagate_covariance respectively. Do not combine
                    these responsibilities in one function.

    TDD notes:
        - Zero control → assert pos and heading are unchanged (robot doesn't
          drift at rest).
        - Pure forward (control.forward=1.0, turn=0.0) → assert y and heading
          unchanged, x increases by v_max * dt.
        - Pure turn (forward=0.0, turn=1.0) → assert pos roughly unchanged
          (turning in place), heading increases by ω_max * dt.
        - Full forward for N steps → assert pos equals N * v_max * dt (linear
          superposition, no heading drift expected for zero turn).
        - Assert that reversing forward (control.forward=-1.0) moves the robot
          in the −x direction.
        - Assert that the transition is jit-compilable:
          jax.jit(kinematic_transition)(state, control, cfg) runs without error.

    ⚠️  Gotchas:
        - This is the *differentiable surrogate* used by rollout_step in the
          MPC. It must remain fully differentiable (no jnp.floor, jnp.round,
          or discrete branches). The real MuJoCo dynamics will differ slightly —
          any mismatch here is "model drift" and is intentionally captured by
          propagate_model_drift.
        - Heading wrap-around: θ will drift outside [-π, π] over long runs.
          Wrap with jnp.arctan2(jnp.sin(θ'), jnp.cos(θ')) to keep it bounded.
          Failing to wrap causes cos/sin to lose precision and the state_error
          heading component to spike.
        - The car.xml uses a freejoint (6-DOF) for the chassis, not a constrained
          2D joint. The real physics includes pitch, roll, and vertical bounce
          from the ground contact. This model assumes a flat rigid plane — valid
          for smooth floors, but not if obstacles have ramps or the front wheel
          (sphere, size=.015) rides over debris.
        - cfg.dt must match the MuJoCo timestep if used for both real simulation
          and MPC rollout. Mismatched dt values mean the MPC plans for a
          different timescale than the robot actually operates in, causing
          systematic overshoot / undershoot.
    """
    ...


def proprioceptive_safe_mode(
    state: RobotState,
    nearest_obstacle_distance: float,
) -> Control:
    """
    Compute a collision-avoidance override control using only proprioceptive
    data (no external sensor pulse required).

    This is the "Reactive Floor" — the always-on, zero-cost safety layer that
    operates even when the battery is fully depleted or the optimizer is
    currently blind. It uses the rangefinder readings that are always available
    (rf_front, rf_left_diag, rf_right_diag from car.xml) to generate a simple
    reactive control:
        - If nearest distance > safe_zone: return zero control (yield to MPC).
        - If nearest distance ≤ safe_zone: return a backing / turning command
          to move away from the obstacle.

    The safe mode is pre-emptive — simulation_step must check whether to use
    this control instead of the MPC output before applying kinematic_transition.

    Args:
        state:                    Current RobotState. Used for heading and
                                  velocity to compute smooth deceleration.
        nearest_obstacle_distance: float. The minimum reading across all active
                                   rangefinders (rf_front, rf_left_diag,
                                   rf_right_diag, etc. from car.xml). Units: metres.
                                   A value of -1.0 (MuJoCo's sentinel for "no
                                   hit within range") means no obstacle is near.

    Returns:
        Control: A safe override control. If no obstacle is in the danger zone,
                 this returns Control(forward=0.0, turn=0.0, pulse=0.0), which
                 signals to simulation_step that the MPC output should be used
                 instead. If an obstacle is near, it returns a backing/avoidance
                 command.

    TDD notes:
        - Assert that nearest_obstacle_distance = -1.0 (no hit) → returns zero
          control (no override).
        - Assert that nearest_obstacle_distance = 0.05 (very close) → returns
          negative forward (backing away).
        - Assert that the returned Control always respects actuation bounds:
          forward ∈ [-1, 1], turn ∈ [-1, 1], pulse == 0.0 (safe mode never
          triggers a pulse — that would cost energy).
        - Assert that safe mode never sets pulse > 0.0 under any circumstances.
        - Parametric sweep: assert that as nearest_obstacle_distance increases
          from 0 to safe_zone, the magnitude of the override control decreases
          monotonically (proportional response).

    ⚠️  Gotchas:
        - MuJoCo rangefinders return -1.0 when nothing is within their cutoff
          range, not +∞. If you compute jnp.min over all rangefinders naively,
          the -1.0 sentinel will always win, making the robot perpetually think
          an obstacle is at -1 m. Filter out -1.0 values before taking the
          minimum (e.g. jnp.where(readings > 0, readings, jnp.inf)).
        - This function must be jit-compatible. The "override vs. passthrough"
          decision must use jax.lax.cond on nearest_obstacle_distance, not a
          Python if statement.
        - The safe zone threshold is not in Config yet. Add it as
          cfg.safe_zone_distance (suggested default: 0.15 m, ~1× chassis width)
          so it can be tuned per mission profile.
        - During normal MPC operation the optimizer already includes uncertainty-
          weighted obstacle avoidance in trajectory_cost. Safe mode is the
          hard floor that operates when the optimizer has gone blind (uncertainty
          too high, no recent pulse). Ensure the two layers don't fight each
          other — if safe mode fires constantly, it is a sign the optimizer's
          obstacle term is under-weighted.
    """
    ...


def propagate_covariance(
    covariance: jnp.ndarray,
    control: Control,
    cfg: Config,
) -> jnp.ndarray:
    """
    Advance the belief covariance forward one timestep under motion, without
    incorporating new sensor measurements.

    Implements the predict step of an Extended Kalman Filter (EKF):
        Σ' = F Σ Fᵀ + Q

    where F is the Jacobian of kinematic_transition with respect to the state,
    and Q = cfg.process_noise * I is the isotropic process noise matrix. This
    function does NOT perform the update step — that is handled by
    update_belief_from_measurement in sensing.py.

    The covariance trace (total uncertainty) must strictly increase with every
    call to this function (before any sensing). If it stays flat or decreases,
    the robot will never accumulate enough uncertainty to justify triggering a
    sensor pulse — breaking the core Sensing Economy hypothesis.

    Args:
        covariance: jnp.ndarray shape (state_dim, state_dim), dtype float32.
                    Current belief covariance. Must be positive semi-definite.
        control:    Current control. Used to compute the motion Jacobian F
                    (turning increases angular uncertainty faster than straight
                    driving; high velocity amplifies positional uncertainty).
        cfg:        Config. Used fields:
                    - cfg.process_noise : scalar Q diagonal value. This is the
                                         primary knob controlling how quickly
                                         the robot "goes blind" between pulses.
                    - cfg.dt            : needed to scale the Jacobian correctly.

    Returns:
        jnp.ndarray: Updated covariance, shape (state_dim, state_dim).
                     Guaranteed to have a larger trace than the input
                     (because Q is positive definite with process_noise > 0).
                     Must remain symmetric positive semi-definite.

    TDD notes:
        - Assert covariance_trace(output) > covariance_trace(input) for any
          cfg.process_noise > 0 (uncertainty always grows without sensing).
        - Assert output is symmetric: jnp.allclose(output, output.T).
        - Assert output is positive semi-definite: all eigenvalues >= 0
          (use jnp.linalg.eigvalsh).
        - Assert that higher control magnitude (faster motion) produces a
          larger trace increase than zero control (motion amplifies uncertainty).
        - Assert that over N steps with no sensing, the trace increases by
          approximately N * state_dim * cfg.process_noise (lower bound from
          the Q term alone).

    ⚠️  Gotchas:
        - Symmetry must be enforced explicitly: use (Σ' + Σ'ᵀ) / 2 before
          returning. Floating-point arithmetic will break symmetry after ~100
          steps, and a non-symmetric covariance will cause the Cholesky
          decomposition in sensing.py to fail silently or produce NaN.
        - If cfg.process_noise is too small, the robot will rarely trigger
          pulses (uncertainty grows slowly). If it is too large, the robot will
          pulse every step regardless of cfg.sensing_weight. Tune it so the
          "natural" pulse interval is a meaningful design variable.
        - The Jacobian F depends on heading θ via cos/sin. Ensure the heading
          in the state is consistently wrapped to [-π, π] before computing F,
          or the Jacobian will be inaccurate for long-running missions.
        - state_dim is implicit. If RobotState is extended (e.g. adding a
          battery state to the belief), covariance shape must grow to match.
          This is a silent shape-mismatch bug if not caught by tests.
    """
    ...


def propagate_model_drift(
    latent_drift: jnp.ndarray,
    control: Control,
    cfg: Config,
) -> jnp.ndarray:
    """
    Advance the latent model-drift vector forward one timestep, representing
    the accumulated discrepancy between the kinematic surrogate model and the
    true MuJoCo dynamics.

    Model drift captures the "unknown unknowns" — effects not represented in
    kinematic_transition: wheel slip, chassis bounce (the front wheel is a
    sphere in car.xml, not a cylinder), joint damping (damping=".03" in the
    default joint spec), and obstacle deflections. As the robot moves without
    sensing, drift accumulates and the MPC's predicted trajectory diverges from
    reality.

    The drift vector augments the state uncertainty and is used in trajectory_cost
    via cfg.drift_weight. High drift → high cost → optimizer incentivised to
    trigger a pulse to re-anchor the belief.

    Args:
        latent_drift: jnp.ndarray shape (state_dim,). Current drift estimate.
                      Initialized to zero in initialize_robot. Grows over time,
                      decays after sensor pulses (reset or decayed in
                      update_belief_from_measurement).
        control:      Current control. Higher forward/turn magnitudes increase
                      drift faster (more aggressive motion → more model error).
        cfg:          Config. Used fields:
                      - cfg.uncertainty_growth: scalar drift growth rate.
                        Multiplied by control magnitude to compute the per-step
                        increment. This is the primary knob governing how quickly
                        "blindness" costs the robot.
                      - cfg.process_noise: used as a lower bound on drift
                        growth (drift grows even at rest due to process noise).

    Returns:
        jnp.ndarray: Updated drift vector, shape (state_dim,). Magnitude
                     monotonically increases with each call (no decay without
                     sensing).

    TDD notes:
        - Assert jnp.linalg.norm(output) >= jnp.linalg.norm(latent_drift) for
          any valid control (drift never spontaneously decreases).
        - Assert that zero control still produces a small drift increase
          (process_noise floor).
        - Assert that high-magnitude control produces larger drift increase
          than zero control (motion amplifies drift).
        - Assert that after N steps of zero control, drift magnitude ≈
          N * process_noise (linear growth at rest).
        - Assert that high cfg.uncertainty_growth produces faster drift growth
          than low cfg.uncertainty_growth, all else equal.

    ⚠️  Gotchas:
        - Drift accumulation is the primary mechanism driving the robot to sense.
          If this function is a no-op or grows too slowly, the robot will never
          pay for a pulse, and you will observe "always-blind" behaviour. Profile
          the drift growth rate against the information_weight in trajectory_cost
          to ensure the incentive to sense fires at a reasonable interval.
        - Drift is reset (or decayed) when a pulse fires in
          update_belief_from_measurement. Ensure those two functions use the
          same units and scale for the drift vector, or the reset will
          under/over-correct.
        - The latent_drift vector lives in a different space from the covariance
          matrix in propagate_covariance. They are complementary uncertainty
          representations — drift is epistemic (model error), covariance is
          aleatoric (sensor noise). Do not conflate them: do not add drift to
          the covariance diagonal directly, as this double-counts uncertainty
          in the cost function.
    """
    ...


def integrate_energy(
    state: RobotState,
    control: Control,
    cfg: Config,
) -> RobotState:
    """
    Deduct energy from the battery for one timestep of actuation and compute
    the per-step power consumption.

    Energy model:
        - Idle cost   : cfg.idle_energy_cost per step (always-on electronics,
                        IMU, gyroscope from car.xml sensors).
        - Drive cost  : cfg.drive_energy_cost * (|forward| + |turn|) — linear
                        in actuator effort, matching the actuatorfrc sensors
                        (motor_forward_frc, motor_turn_frc) in car.xml.
        - Pulse cost  : cfg.pulse_energy_cost * control.pulse — large fixed
                        cost for the rangefinder + belief update computation.
                        This is the metabolic cost of sensing.

    NOTE: Pulse cost is applied here, not in sensing.py, to keep all battery
    accounting in one place. The pulse must have already been binarized by
    relaxed_to_binary_pulses before this function is called.

    Args:
        state:   Current RobotState. The battery field will be decremented.
        control: Control to apply. Used fields: forward, turn, pulse.
        cfg:     Config. Used fields: idle_energy_cost, drive_energy_cost,
                 pulse_energy_cost.

    Returns:
        RobotState: Identical to input except battery is decremented by the
                    total step energy cost. Battery is floored at 0.0 (never
                    goes negative). All other fields are passed through unchanged.

    TDD notes:
        - Idle-only test: zero control → assert battery drops by exactly
          cfg.idle_energy_cost.
        - Drive test: forward=1.0, turn=0.0, pulse=0 → assert battery drops by
          idle_energy_cost + drive_energy_cost * 1.0.
        - Pulse test: forward=0, turn=0, pulse=1 → assert battery drops by
          idle_energy_cost + pulse_energy_cost (confirming the large pulse hit).
        - Combined test: forward=0.5, turn=0.5, pulse=1 → verify arithmetic
          matches the energy model formula above.
        - Floor test: set state.battery = 0.001, any control → assert output
          battery == 0.0, not negative.
        - Monotonicity: assert output.battery <= state.battery for any input
          (energy never increases from actuation).
        - Assert higher |forward| costs strictly more than lower |forward|
          (linear cost validated).

    ⚠️  Gotchas:
        - The floor at 0.0 (jnp.maximum(battery - cost, 0.0)) means energy
          costs are silently absorbed once the battery is dead. This is
          physically correct but means mission_terminated must be checked
          *after* integrate_energy to catch the exact depletion step.
        - Pulse cost is large relative to drive cost by design (15× in CONFIG).
          Ensure the test suite validates this ratio explicitly — it is the
          core economic incentive, and accidentally equalising them would make
          the Sensing Economy hypothesis untestable.
        - The actuatorfrc sensors in car.xml measure actual motor forces, which
          differ from control commands due to damping (joint damping=".03") and
          actuator limits. This function uses control magnitude as a proxy for
          power, not the true force sensor values. For a higher-fidelity model,
          read motor_forward_frc and motor_turn_frc from the sensor array and
          use them here instead.
        - If control.pulse is a float (not yet binarized), the energy deduction
          will be fractional: e.g. pulse=0.3 deducts 0.3 * pulse_energy_cost.
          This is technically correct for the relaxed optimizer pass but wrong
          for real simulation. Always call relaxed_to_binary_pulses before
          integrate_energy in the simulation loop.
    """
    ...


def integrate_distance(
    state: RobotState,
    previous_position: jnp.ndarray,
) -> RobotState:
    """
    Accumulate the Euclidean displacement from previous_position into the
    robot's total odometry distance counter.

    This counter feeds directly into the final Efficiency Score:
        efficiency = state.total_distance / (battery_capacity - state.battery)

    A higher score means more ground covered per unit energy — the primary
    optimization target for the Sensing Economy hypothesis.

    Args:
        state:             Current RobotState after kinematic_transition.
                           Used fields: pos (current position), total_distance
                           (cumulative odometer, initialised to 0.0 in
                           initialize_robot).
        previous_position: jnp.ndarray shape (2,). World-frame [x, y] of the
                           robot at the previous timestep, before the current
                           kinematic_transition was applied. Must be captured
                           *before* calling kinematic_transition, not after.

    Returns:
        RobotState: Identical to input except total_distance is incremented by
                    ||state.pos − previous_position||₂. All other fields
                    unchanged.

    TDD notes:
        - Assert that calling with identical state.pos and previous_position
          (zero displacement) leaves total_distance unchanged.
        - Assert that N steps of constant velocity v for time dt accumulate
          total_distance ≈ N * v * dt (within float32 rounding).
        - Assert total_distance is strictly non-decreasing across any sequence
          of calls (distance is never negative).
        - Assert that the distance uses the 2D Euclidean norm of (x, y) — not
          the 3D norm including z — since the robot operates on a flat plane.

    ⚠️  Gotchas:
        - previous_position must be captured before kinematic_transition, not
          after. In simulation_step, the order must be:
              prev_pos = state.pos
              new_state = kinematic_transition(state, control, cfg)
              new_state = integrate_distance(new_state, prev_pos)
          Reversing the order will always produce zero displacement.
        - The Efficiency Score denominator is energy *spent*, not total time.
          A robot that sits still has infinite efficiency (zero displacement,
          zero energy — division by zero). Add a small epsilon to the
          denominator in the analytics layer: max(energy_spent, 1e-6).
        - If state.pos is 3D (x, y, z) from the freejoint in car.xml, this
          function should use only the [:2] slice. A 3D distance measurement
          would inflate odometry whenever the chassis pitches/bounces vertically
          on rough terrain.
        - For wheel-encoder-based odometry (an alternative implementation using
          left_encoder / right_encoder from car.xml), the cumulative joint
          position must be differenced from the previous step — not integrated
          from velocity — to match MuJoCo's hinge joint semantics.
    """
    ...