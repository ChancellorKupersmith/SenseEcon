# sensing.py
"""
Purpose:
    The information acquisition layer. This is where "Fog of War" meets the
    "Metabolic Cost."
Function:
    Updates the agent's internal BeliefState based on noisy measurements.
    Calculates Information Gain (KL Divergence or Change in Trace).
TDD Goal:
    Verify that a perform_sensor_pulse reduces the covariance trace. If the
    uncertainty goes up after a pulse, your Kalman/Bayesian update is inverted.
⚠️ Gotchas:
    Numerical Stability: Covariance matrices must remain Positive Semi-Definite.
    Use jnp.linalg.cholesky tests to ensure the matrix hasn't "collapsed" into
    a non-physical state.
"""

import jax.numpy as jnp

from architecture import RobotState, WorldState, Observation, Config


def perform_sensor_pulse(
    state: RobotState,
    world: WorldState,
    cfg: Config,
) -> Observation:
    """
    Execute a sensor pulse and return a noisy observation of the robot's
    current environment.

    A "pulse" simulates the activation of the rangefinder array defined in
    car.xml (rf_front, rf_left_diag, rf_right_diag, rf_left_side,
    rf_right_side, rf_rear) plus the GPS site and IMU. The pulse returns
    distances to the nearest obstacle in each rangefinder direction, the
    robot's GPS-frame position, and IMU linear acceleration + angular rate.

    The observation is corrupted by additive Gaussian noise (the measurement
    model H + noise). Noise magnitude should scale inversely with
    pulse_strength — a stronger pulse (more energy invested) yields a cleaner
    observation.

    This function reads the *world ground truth* and adds noise. It does NOT
    read from the MuJoCo physics engine directly — it uses world.obstacles and
    state.pos to compute geometric range estimates, keeping the function pure.

    Args:
        state: Current RobotState. Used fields: pos, heading (to compute
               rangefinder directions in world frame).
        world: WorldState. Used fields: obstacle geometry (positions and
               extents), for ray-casting to compute true range values.
        cfg:   Config. Used fields:
               - cfg.pulse_radius: maximum detection range in metres. Rays
                 that exceed this distance return the cfg.pulse_radius
                 value (not MuJoCo's -1.0 sentinel — convert at this boundary).

    Returns:
        Observation: A struct containing:
            - ranges     : jnp.ndarray shape (6,), noisy rangefinder readings
                           in the order [front, left_diag, right_diag,
                           left_side, right_side, rear]. Values in [0,
                           cfg.pulse_radius]. No -1.0 sentinels — out-of-range
                           returns cfg.pulse_radius.
            - position   : jnp.ndarray shape (2,), noisy GPS position.
            - imu_accel  : jnp.ndarray shape (3,), noisy accelerometer reading.
            - imu_gyro   : jnp.ndarray shape (3,), noisy gyroscope reading.

    TDD notes:
        - Assert ranges shape is (6,) with values in [0, cfg.pulse_radius].
        - Assert no -1.0 sentinels in ranges (out-of-range must be capped
          at pulse_radius, not left as the MuJoCo sentinel).
        - Ray-cast test: place robot at origin facing +x, place a wall at x=0.5.
          Assert ranges[0] (front) ≈ 0.5 (within noise tolerance).
        - Assert that with zero noise, ranges match the geometric ground truth
          exactly (pure ray-cast is correct before noise is added).
        - Reproducibility: with a fixed PRNGKey, two calls produce identical
          observations (determinism test).
        - Assert observation position is within cfg.pulse_radius of world.goal
          when the robot is at the goal (GPS noise doesn't teleport the reading
          outside the map).

    ⚠️  Gotchas:
        - MuJoCo's rangefinder sentinel is -1.0 for "no hit within range." This
          function must convert -1.0 → cfg.pulse_radius before returning so that
          downstream Bayesian update code never encounters negative ranges.
        - The six rangefinder sites in car.xml are positioned and oriented in
          the *body frame*. Their world-frame directions change as the robot
          rotates. Compute each ray direction as: world_dir = R(heading) @ body_dir,
          where body_dir is derived from the site quat in car.xml. Hardcoding
          world-frame directions will give correct results only at heading=0.
        - Ray-casting against the box and cylinder obstacles in car.xml
          requires different geometric primitives (AABB vs. circle in 2D).
          Ensure both are implemented and tested separately before compositing.
        - This function must be called only when control.pulse == 1.0 (after
          binarization). Calling it every step and discarding the result wastes
          computation and, if PRNG state is advanced, will break reproducibility
          for the no-pulse path.
    """
    ...


def update_belief_from_measurement(
    state: RobotState,
    observation: Observation,
    pulse_strength: float,
    cfg: Config,
) -> RobotState:
    """
    Perform the Kalman (or Bayesian) measurement update step to incorporate a
    new observation into the robot's belief state.

    Implements the EKF update equations:
        K  = Σ Hᵀ (H Σ Hᵀ + R)⁻¹       (Kalman gain)
        μ' = μ + K (z − h(μ))             (state mean update)
        Σ' = (I − K H) Σ                  (Joseph form recommended for stability)

    where z is the observation vector, h(μ) is the predicted observation from
    the current mean, H is the measurement Jacobian, and R is the measurement
    noise covariance (scales inversely with pulse_strength).

    After the update, the drift vector in the state should be decayed or reset
    to reflect that the robot has re-anchored its belief to real sensor data.

    Args:
        state:         Current RobotState. The belief covariance and mean will
                       be updated. Battery is NOT touched here (deducted by
                       integrate_energy).
        observation:   Observation struct returned by perform_sensor_pulse.
        pulse_strength: float in [0, 1]. Scales the measurement noise R:
                        R = base_noise / pulse_strength. A stronger pulse
                        (pulse_strength=1.0) has lower noise, producing a
                        larger covariance reduction.
        cfg:           Config. Used fields: process_noise (used to define the
                       base measurement noise covariance R).

    Returns:
        RobotState: Updated state with reduced covariance trace, updated
                    position mean (corrected toward observation), and decayed
                    latent_drift. Battery and heading are unchanged.

    TDD notes:
        - Core invariant: assert covariance_trace(output) < covariance_trace(input).
          This is the primary TDD goal for the entire sensing module — if this
          fails, the update is inverted.
        - Assert output covariance is positive semi-definite:
          all(jnp.linalg.eigvalsh(output.belief.covariance) >= -1e-6).
        - Assert output covariance is symmetric:
          jnp.allclose(output.belief.covariance, output.belief.covariance.T).
        - Assert that a perfect observation (zero noise, z == h(μ)) produces a
          covariance reduction with zero mean correction (the mean was already
          correct; only uncertainty changes).
        - Assert that a highly surprising observation (|z − h(μ)| large) produces
          a larger mean correction than a barely-surprising one.
        - Pulse_strength sweep: assert that pulse_strength=1.0 produces a
          smaller output covariance trace than pulse_strength=0.1 (stronger
          pulse = more information gain).
        - Assert latent_drift magnitude is strictly smaller after update than
          before (re-anchoring reduces drift).

    ⚠️  Gotchas:
        - Use the Joseph stabilized form for the covariance update:
          Σ' = (I − KH) Σ (I − KH)ᵀ + K R Kᵀ
          rather than the simpler Σ' = (I − KH) Σ. The simpler form loses
          symmetry and positive-definiteness after many update cycles under
          float32, causing Cholesky failures in subsequent steps.
        - The matrix inversion (H Σ Hᵀ + R)⁻¹ will NaN if the innovation
          covariance is singular. This can happen if R ≈ 0 (extremely strong
          pulse) or if Σ has collapsed. Use jnp.linalg.solve rather than
          explicit inversion, and add a small ridge: R + 1e-6 * I.
        - pulse_strength appears in the denominator of R. A pulse_strength
          of exactly 0.0 would produce R = ∞ (no information), which is
          mathematically correct but may require special handling to avoid
          divide-by-zero. Guard with jnp.maximum(pulse_strength, 1e-8).
        - The observation from car.xml's rangefinders is in the body frame.
          The state is in the world frame. The measurement Jacobian H must
          account for the body-to-world rotation at the current heading — a
          heading-dependent Jacobian is easy to forget when using a linearised
          EKF approximation.
    """
    ...


def expected_information_gain(
    prior_covariance: jnp.ndarray,
    posterior_covariance: jnp.ndarray,
) -> float:
    """
    Quantify the information gained from a sensor update as the reduction in
    belief entropy, measured by the decrease in log-determinant of the
    covariance matrix.

    Information gain ≈ 0.5 * (log|Σ_prior| − log|Σ_posterior|)
                     = covariance_logdet(prior) − covariance_logdet(posterior)

    This is half the KL divergence between two zero-mean Gaussians sharing the
    same mean but differing in covariance, measuring purely how much the belief
    "tightened." It is used in analytics to produce the Information Gain vs.
    Energy Drain curve — the core diagnostic for the Sensing Economy hypothesis.

    Args:
        prior_covariance:     jnp.ndarray shape (n, n). Belief covariance
                              *before* the sensor update (from
                              propagate_covariance output).
        posterior_covariance: jnp.ndarray shape (n, n). Belief covariance
                              *after* the sensor update (from
                              update_belief_from_measurement output).

    Returns:
        float: Non-negative scalar. Larger values indicate more information
               was gained. Zero means the observation was completely
               uninformative (posterior == prior). Negative values indicate
               a bug (covariance grew after sensing).

    TDD notes:
        - Assert output >= 0.0 for any valid prior/posterior pair where
          posterior was produced by update_belief_from_measurement.
        - Assert output == 0.0 when prior == posterior (no update occurred).
        - Assert output > 0.0 whenever covariance_trace(posterior) 
          covariance_trace(prior) (sensing was informative).
        - Assert output is finite (not NaN or ±inf) for well-conditioned inputs.
        - Scaling test: if posterior = 0.5 * prior (all uncertainty halved),
          assert output matches the expected log-det reduction analytically.
        - Assert that higher pulse_strength in update_belief_from_measurement
          produces higher expected_information_gain (stronger pulse = more info).

    ⚠️  Gotchas:
        - If either covariance matrix is singular or near-singular, log|Σ| = -∞
          and the result is undefined. Always check that both matrices are
          positive definite before calling. Use covariance_logdet's Cholesky-
          based implementation which will raise (or return NaN) on singular input
          rather than silently returning -∞.
        - The logdet formulation is more numerically stable than the trace-
          difference covariance_trace(prior) − covariance_trace(posterior) for
          high-dimensional state spaces, but less interpretable at a glance.
          Both metrics are worth computing; use trace-difference for fast
          simulation-time checks and logdet for final analytics.
        - Information gain is always non-negative for a consistent Bayesian
          update. If you observe negative values in production, it means either
          the Kalman update is numerically unstable (asymmetric or indefinite
          covariance) or the prior passed in was already the posterior (called
          in the wrong order).
    """
    ...


def covariance_trace(
    covariance: jnp.ndarray,
) -> float:
    """
    Compute the trace (sum of diagonal elements) of a covariance matrix as a
    scalar measure of total belief uncertainty.

    The trace equals the sum of all marginal variances and is the most
    computationally efficient uncertainty scalar: O(n) vs O(n³) for log-det.
    It is used:
        - In trajectory_cost as the uncertainty_weight * trace(Σ) cost term.
        - In TDD assertions to verify that sensing reduces and drift
          increases uncertainty.
        - In step_records to produce the uncertainty timeseries for analytics.

    Args:
        covariance: jnp.ndarray shape (n, n). Must be square. Does not need
                    to be PSD for the trace computation, but callers should
                    ensure PSD invariants are maintained elsewhere.

    Returns:
        float: Scalar sum of diagonal entries. Non-negative for any PSD input.

    TDD notes:
        - Assert covariance_trace(jnp.eye(n)) == n (identity matrix).
        - Assert covariance_trace(jnp.zeros((n, n))) == 0.0.
        - Assert covariance_trace(k * jnp.eye(n)) == k * n (linearity).
        - Assert output is a scalar (shape () after jit).
        - Assert non-negativity for any matrix produced by
          propagate_covariance or update_belief_from_measurement.

    ⚠️  Gotchas:
        - jnp.trace() is straightforward, but ensure the input is 2D. If
          covariance is accidentally a 1D vector (diagonal only, a common
          compact representation), jnp.trace will raise a shape error. Add
          an input shape assertion.
        - Under jax.jit, the return type is a jnp scalar, not a Python float.
          Code that does `if covariance_trace(Σ) > threshold` will fail at
          trace time with a ConcretizationTypeError. Use jax.lax.cond or
          call outside jit.
        - Trace is a coarser uncertainty measure than log-det: two matrices
          with the same trace can have very different information content if
          one has a highly anisotropic spread. For the full analytical picture,
          cross-reference with covariance_logdet in the analytics pass.
    """
    ...


def covariance_logdet(
    covariance: jnp.ndarray,
) -> float:
    """
    Compute the log-determinant of a covariance matrix as a stable scalar
    measure of the total belief volume in probability space.

    Uses the Cholesky decomposition for numerical stability:
        log|Σ| = 2 * Σᵢ log(L[i, i])

    where L is the lower-triangular Cholesky factor of Σ. This avoids the
    catastrophic cancellation that occurs when computing det(Σ) directly
    for large or near-singular matrices.

    The log-det is used in expected_information_gain and in the final analytics
    report to compare information efficiency across mission variants.

    Args:
        covariance: jnp.ndarray shape (n, n). Must be symmetric positive
                    definite (SPD) for the Cholesky decomposition to succeed.
                    Near-PSD inputs (very small negative eigenvalues from
                    floating-point drift) should be regularized before calling.

    Returns:
        float: Scalar log-determinant. Returns -∞ for a singular matrix
               (zero eigenvalue). Returns NaN if Cholesky fails (non-PSD input).

    TDD notes:
        - Assert covariance_logdet(jnp.eye(n)) == 0.0 (det(I) = 1, log(1) = 0).
        - Assert covariance_logdet(k * jnp.eye(n)) == n * log(k).
        - Assert output is strictly less than covariance_logdet(prior) when
          called on a posterior produced by update_belief_from_measurement
          (information gain is positive).
        - Assert output is finite for any well-conditioned covariance.
        - Cholesky-failure test: pass a non-PSD matrix (e.g. negative diagonal)
          and assert the output is NaN, not a silently incorrect value — this
          validates that the Cholesky path is actually being taken.

    ⚠️  Gotchas:
        - jnp.linalg.slogdet is an alternative (returns sign + logabsdet)
          but is slower than the Cholesky path for the PSD case. Prefer
          Cholesky unless you need to handle non-PSD inputs gracefully.
        - If the covariance has not been symmetry-enforced (see
          propagate_covariance gotchas), Cholesky may fail on a matrix that
          is mathematically PSD but asymmetric due to floating-point drift.
          Always enforce (Σ + Σᵀ) / 2 before calling this function.
        - A collapsed covariance (one or more zero eigenvalues, e.g. the robot
          is perfectly certain about one axis) returns -∞. This will propagate
          as -∞ through expected_information_gain. Guard with a check:
          if any diagonal element < 1e-8, add a regularisation ridge before
          computing logdet.
        - Under jax.jit, Cholesky errors are not raised as Python exceptions —
          they produce NaN silently. The only way to detect them is to check
          the output for NaN with jnp.isnan(output) in a subsequent assertion
          step or via jax.debug.callback.
    """
    ...


def update_fog_of_war(
    fog_grid: jnp.ndarray,
    robot_position: jnp.ndarray,
    pulse_strength: float,
    pulse_radius: float,
) -> jnp.ndarray:
    """
    Reveal a circular region of the fog-of-war grid centered on the robot's
    current position, scaled by the pulse radius and strength.

    This function is the visual/spatial counterpart to update_belief_from_measurement:
    while that function updates the internal statistical belief, this function
    updates the external spatial map. Both are triggered by a sensor pulse.

    The reveal logic:
        For each grid cell (i, j):
            dist = ||cell_world_pos − robot_position||₂
            fog_grid[i, j] = max(0, fog_grid[i, j] − pulse_strength)
                             if dist <= pulse_radius else fog_grid[i, j]

    Cells at distance > pulse_radius are untouched. Revealed cells are clamped
    to 0 (cannot become negative / "more than fully revealed").

    Args:
        fog_grid:       jnp.ndarray shape (map_size, map_size), dtype float32.
                        Values in [0, 1]: 1.0 = fully occluded, 0.0 = fully
                        revealed. The battery visualization in the animation
                        uses this grid to render the "Fog of War" overlay.
        robot_position: jnp.ndarray shape (2,). World-frame [x, y] of the
                        robot at the time of the pulse. Must be converted to
                        grid coordinates internally using the same
                        world-to-grid mapping as initialize_world.
        pulse_strength: float in [0, 1]. Scales the reveal amount per cell.
                        pulse_strength=1.0 fully clears cells within radius.
                        pulse_strength=0.5 partially clears them.
        pulse_radius:   float. Reveal radius in *world-frame metres*. Must be
                        converted to grid cells internally. Corresponds to
                        cfg.pulse_radius.

    Returns:
        jnp.ndarray: Updated fog grid, shape (map_size, map_size). Revealed
                     cells have lower values; unrevealed cells are unchanged.
                     Values remain in [0, 1] (clamped).

    TDD notes:
        - Assert output shape == input shape (grid is never resized).
        - Assert all output values are in [0, 1].
        - Assert visible_fraction(output) >= visible_fraction(input) (fog is
          never re-applied by this function).
        - Radius test: place robot at centre, radius=2.0. Assert cells within
          radius 2.0 (world-frame) are fully revealed; cells outside are
          unchanged (exact values match input).
        - Boundary test: place robot at map edge (within pulse_radius of the
          border). Assert no IndexError and out-of-bounds cells are not written.
        - Zero-strength test: pulse_strength=0.0 → assert output == input
          (no change).
        - Full-strength test: pulse_strength=1.0 → assert all cells within
          radius are == 0.0.

    ⚠️  Gotchas:
        - The world-to-grid conversion (metres → pixel index) must match
          initialize_world exactly. A common bug is using different scale
          factors: e.g. initialize_world uses map_size/world_size but this
          function uses a hardcoded pixels-per-meter. One incorrect conversion
          causes the revealed circle to appear offset from the robot's actual
          position.
        - The implementation should avoid a Python for-loop over grid cells
          (O(map_size²) Python overhead). Use vectorized operations:
          compute a distance matrix via jnp.meshgrid + broadcast, then apply
          jnp.where. This is also required for jax.jit compatibility.
        - Out-of-bounds guard: jnp.meshgrid-based distance computation is safe
          (no actual indexing of out-of-bounds cells), but any implementation
          that computes cell indices with floor/ceil must clamp to
          [0, map_size-1] before use.
        - Partial reveals (0 < pulse_strength < 1) mean a cell may require
          multiple pulses to be fully cleared. Ensure the battery bar shows
          a significant drop for even partial pulses, or the visualization
          will mislead — a pulse that barely clears fog is still expensive.
    """
    ...


def epistemic_surprise(
    predicted_observation: Observation,
    actual_observation: Observation,
) -> float:
    """
    Compute the scalar epistemic surprise of an observation — how much the
    actual sensor reading deviated from what the current world model predicted.

    Surprise = ||z_actual − z_predicted||² / (measurement_noise_variance)

    This is the squared Mahalanobis distance between the predicted and actual
    observations. High surprise indicates either:
        (a) The robot's world model is stale and needs updating (high drift).
        (b) An unexpected obstacle or environment change has occurred.
        (c) Sensor noise was anomalously high (single-step spike, not systematic).

    Epistemic surprise drives the "scientific minimalist" learning behaviour:
    if surprise is consistently high on each pulse, the robot should pulse more
    frequently; if surprise is low (world model is accurate), it should pulse
    less frequently and coast in "blind" mode.

    Args:
        predicted_observation: Observation generated by the robot's internal
                               model (forward-predicted from belief state,
                               not from perform_sensor_pulse). This represents
                               what the robot *expected* to see.
        actual_observation:    Observation returned by perform_sensor_pulse.
                               This represents what the robot *actually* saw.

    Returns:
        float: Non-negative scalar surprise value. Zero means the world model
               was perfectly accurate. Larger values indicate greater model
               error. Has no upper bound — extremely surprising observations
               (obstacle where none was expected) can produce very large values.

    TDD notes:
        - Assert output == 0.0 when predicted == actual (no surprise).
        - Assert output > 0.0 for any difference between predicted and actual.
        - Assert output is non-negative for any valid inputs.
        - Assert output is finite for bounded observation values.
        - Scaling test: doubling the observation difference should quadruple
          the surprise (squared norm property).
        - Assert that surprise is higher when the robot hasn't pulsed for many
          steps (stale model) vs. immediately after a pulse (fresh model) —
          test this in integration with the full simulation loop.

    ⚠️  Gotchas:
        - Surprise is a diagnostic and feedback signal, not directly a cost
          term in trajectory_cost (that uses uncertainty_weight * trace(Σ)).
          Conflating the two leads to double-counting: the covariance already
          encodes expected surprise. Epistemic_surprise is for analytics and
          for dynamically adjusting the pulse frequency threshold.
        - If the predicted_observation is computed from a belief state that
          hasn't been updated in many steps (high drift), the predicted ranges
          may be completely wrong (e.g. predicting an empty corridor when a
          wall exists). The surprise value will be very large and potentially
          dominate the analytics signal — clip to a reasonable max for
          visualization purposes.
        - Rangefinder -1.0 sentinels must have been converted to pulse_radius
          by perform_sensor_pulse before reaching this function. If a -1.0
          leaks through, the squared difference against a predicted value of
          e.g. 0.3 will be ≈ 1.69, falsely indicating moderate surprise.
        - The denominator (measurement_noise_variance) must be consistent with
          the R matrix used in update_belief_from_measurement. If they diverge,
          surprise values will not be comparable across different pulse strengths.
    """
    ...