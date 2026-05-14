# optimizer.py
"""
Purpose:
    The agent's "Predictive Brain." Calculates the metabolic cost-benefit
    analysis of future actions.
Function:
    Minimizes the Objective Function. Decides whether to "spend" energy on a
    sensor pulse to reduce uncertainty.
TDD Goal:
    Verify that if sensing_weight is set to infinity, the optimized control
    sequence results in zero sensing pulses.
⚠️ Gotchas:
    Relaxation: The pulse variable is continuous [0, 1] during optimization to
    allow gradients to flow, but the world may treat it as binary. Check for
    "zombie pulses" (values like 0.0001) that drain energy without providing data.
    Local Minima: MPC can get stuck. Test with different horizon lengths to
    ensure it sees far enough to care about the goal.
"""

import jax
import jax.numpy as jnp

from architecture import RobotState, Control, Config


def initialize_control_sequence(
    horizon: int,
) -> jnp.ndarray:
    """
    Produce a warm-start control sequence for the MPC optimizer.

    Returns a zero-initialized array of shape (horizon, control_dim) where
    control_dim = 3: [forward ∈ [-1,1], turn ∈ [-1,1], pulse ∈ [0,1]].
    Zeros correspond to "coast, no turn, no pulse" — a safe, energy-conserving
    prior that biases the optimizer toward inaction rather than thrashing.

    The pulse dimension is initialized to 0.0 (no sensing) because sensing is
    expensive; the optimizer must accumulate sufficient uncertainty-reduction
    benefit to overcome the sensing_weight penalty before raising it above the
    binary threshold.

    Args:
        horizon: Number of timesteps in the MPC planning window. Must match
                 cfg.horizon at the call site. Passing a mismatched value will
                 produce a control array that rollout_trajectory cannot consume
                 (shape error at scan time).

    Returns:
        jnp.ndarray: Shape (horizon, 3), dtype float32, all zeros.

    TDD notes:
        - Assert output shape is exactly (horizon, 3).
        - Assert all values are 0.0.
        - Assert dtype is float32 (not float64 — JAX defaults to 32-bit).
        - Parametrise over horizon values [1, 16, 32, 128] to confirm no
          off-by-one in the allocation.

    ⚠️  Gotchas:
        - Zero initialization is only a good warm start on the first MPC call.
          In run_simulation, subsequent calls should warm-start by shifting the
          previous solution: controls[1:] prepended with a zeros row. This
          reduces optimizer iterations and improves temporal consistency. If
          this function is called every step rather than just at t=0, each
          step pays the full convergence cost unnecessarily.
        - The control_dim=3 is currently implicit. If the Control struct gains
          a fourth dimension (e.g. a braking signal), this function must be
          updated — there is no runtime check linking it to the Control type.
    """
    ...


def rollout_step(
    carry,
    control_vector,
):
    """
    Advance one step of the differentiable MPC rollout for gradient computation.

    This is the inner body of the jax.lax.scan inside rollout_trajectory. It
    applies a single control vector to the current predicted state, accumulates
    the per-step cost, and returns the updated carry for the next step.

    Unlike simulation_step (which uses the real MuJoCo dynamics), this function
    uses the differentiable surrogate model from dynamics.kinematic_transition
    so that jax.grad can flow gradients back through the entire horizon.

    Args:
        carry: A tuple (predicted_state: RobotState, cumulative_cost: float).
               predicted_state is the differentiable estimate of where the robot
               will be after applying previous controls; it does NOT correspond
               to real sensor measurements.
               cumulative_cost accumulates the objective function value across
               the horizon.
        control_vector: jnp.ndarray shape (3,) — [forward, turn, pulse] for
                        this step, sliced from the full (horizon, 3) controls
                        array by the outer scan.

    Returns:
        tuple:
            new_carry  : (next_predicted_state, cumulative_cost + step_cost).
            step_output: Per-step diagnostics pytree (predicted position,
                         step cost breakdown: state_error, control_cost,
                         sensing_cost, uncertainty_cost). Stacked by scan
                         into shape (horizon, ...) in rollout_trajectory.

    TDD notes:
        - Assert cumulative_cost is strictly non-negative after any step
          (all cost terms are non-negative by construction).
        - Assert that a zero control vector (no motion, no pulse) produces
          a cost dominated by uncertainty_weight * covariance_trace (drift
          accumulates even at rest).
        - Assert that setting pulse=1.0 adds exactly sensing_weight to the
          step cost relative to pulse=0.0, all else equal.
        - Gradient test: call jax.grad(lambda c: rollout_step(carry, c)[0][1])
          on control_vector and assert the gradient is finite and non-zero
          (the cost is actually differentiable with respect to controls).

    ⚠️  Gotchas:
        - The predicted_state in the carry is a fictitious forward-simulation,
          not the real robot state. If you accidentally pass real sensor
          measurements into this carry (e.g. from the outer simulation loop),
          the MPC will over-fit to the current observation and lose its
          predictive horizon.
        - Pulse cost must be applied even for fractional pulse values (the
          continuous relaxation). A common bug is gating the cost on
          pulse > 0.5, which makes the cost landscape discontinuous and
          kills gradient flow.
        - The kinematic_transition used here must be the *differentiable
          surrogate*, not the MuJoCo-backed version. Using the real dynamics
          here would require differentiating through the MuJoCo C++ bindings,
          which is not supported.
    """
    ...


def rollout_trajectory(
    initial_state: RobotState,
    controls: jnp.ndarray,
    goal: jnp.ndarray,
    cfg: Config,
):
    """
    Simulate the full MPC planning horizon and return per-step state predictions
    and cost breakdown.

    Wraps rollout_step in a jax.lax.scan over cfg.horizon steps. This is the
    forward pass of the MPC: given a candidate control sequence, it predicts
    where the robot will be at each step and how much each step costs.
    trajectory_cost calls this function and sums the output to produce a scalar
    for jax.grad.

    Args:
        initial_state: RobotState at the start of the planning horizon. In
                       simulation, this is the current real state; during
                       warm-start reuse it may be the previous step's final
                       predicted state.
        controls:      jnp.ndarray shape (cfg.horizon, 3). The candidate control
                       sequence to evaluate. The pulse dimension (index 2) is
                       continuous [0, 1] during optimization.
        goal:          jnp.ndarray shape (2,). World-frame [x, y] target.
                       Used to compute state_error at each predicted step.
        cfg:           Config. Consumed fields:
                       - cfg.horizon          : scan length.
                       - cfg.dt               : passed to kinematic_transition.
                       - cfg.state_weight     : goal-distance penalty.
                       - cfg.control_weight   : control-effort penalty.
                       - cfg.sensing_weight   : pulse cost penalty.
                       - cfg.uncertainty_weight: covariance-trace penalty.
                       - cfg.drift_weight     : model-drift penalty.

    Returns:
        tuple:
            predicted_states: Pytree of shape (cfg.horizon, ...) — the predicted
                              RobotState at each step of the horizon.
            cost_breakdown:   Pytree of per-step cost components, shape
                              (cfg.horizon,) each. Summed by trajectory_cost.

    TDD notes:
        - Assert predicted_states has leading dimension == cfg.horizon.
        - Assert that with a zero control sequence and robot already at goal,
          cost is dominated by uncertainty growth alone (state_error ≈ 0).
        - Assert that with a straight-line control toward the goal, the final
          predicted position is closer to the goal than the initial position
          (the model is at least directionally correct).
        - Differentiability test: assert jax.grad(lambda c:
          rollout_trajectory(s, c, g, cfg)[1].sum())(controls) is finite and
          non-NaN for all valid control inputs.

    ⚠️  Gotchas:
        - This function is called inside optimize_controls which is @jax.jit.
          Any Python-level print, assertion, or control flow here will either
          be silently dropped or raise a ConcretizationTypeError at trace time.
          Use jax.debug.print for in-loop diagnostics.
        - If cfg.horizon is large (e.g. 128), the scan will unroll into a very
          deep XLA graph. Prefer cfg.horizon <= 64 for tractable compile times
          in tests. Mark horizon-sensitivity tests as slow.
        - The goal is a dynamic argument here (not static). If the goal changes
          mid-mission (e.g. dynamic targets), no recompilation is needed — but
          the optimizer must be re-run from scratch each step rather than
          warm-starting, which is expensive.
    """
    ...


def trajectory_cost(
    controls: jnp.ndarray,
    initial_state: RobotState,
    goal: jnp.ndarray,
    cfg: Config,
) -> float:
    """
    Compute the scalar Sensing Economy objective for a candidate control sequence.

    This is the function that jax.grad differentiates inside optimize_controls.
    It calls rollout_trajectory to get per-step costs, then sums them into a
    single scalar. The objective implements the Economic Driver:

        J = Σ_t [ w_state  * ||pos_t − goal||²
                + w_control * ||u_t||²
                + w_sensing * pulse_t
                + w_uncertainty * trace(Σ_t)
                + w_drift    * ||drift_t||²
                + w_time     * t ]

    where all weights come from cfg and t is the step index (time penalty
    incentivises reaching the goal quickly).

    Args:
        controls:      jnp.ndarray shape (cfg.horizon, 3). The control sequence
                       to evaluate. This is the variable that jax.grad
                       differentiates with respect to.
        initial_state: RobotState at the start of the horizon. Treated as a
                       constant by jax.grad (not differentiated).
        goal:          jnp.ndarray shape (2,). Target position.
        cfg:           Config with all weight fields populated.

    Returns:
        float: Scalar total cost. Lower is better. Must be finite and
               differentiable with respect to controls at all valid inputs.

    TDD notes:
        - Assert output is a scalar (shape () or ndim == 0).
        - Assert output is non-negative for all valid inputs (all cost terms
          are non-negative by construction — verify weights are positive).
        - Assert that doubling cfg.sensing_weight doubles the sensing component
          of the cost while leaving state_error unchanged (linearity test).
        - Assert jax.grad(trajectory_cost, argnums=0)(controls, ...) is finite
          and non-NaN for zero controls, random controls, and saturated controls
          (forward=1.0, turn=1.0, pulse=1.0).
        - Assert that cost decreases when controls move the robot toward the
          goal (gradient points in the right direction).
        - Assert that setting cfg.sensing_weight=1e9 makes the pulse term
          dominate and the optimizer (when run) produces pulse ≈ 0.

    ⚠️  Gotchas:
        - The time_weight term (w_time * t) introduces a linear ramp. With a
          large time_weight, the optimizer will prefer crashing into the goal
          immediately over a careful energy-efficient path. Tune this weight
          carefully and test at the extremes.
        - All terms must be differentiable. The ||u||² control cost is smooth,
          but if you add a hard clip (jnp.clip) to enforce ctrlrange [-1, 1]
          from car.xml, the gradient at the boundary is zero — the optimizer
          will stall against the actuator limits. Use a soft penalty instead,
          or apply the clip only after optimization in extract_first_control.
        - NaN propagation: if covariance trace ever goes negative (numerical
          instability), the uncertainty cost term will be negative, the
          gradient will point the wrong way, and the optimizer will diverge.
          Add a jnp.maximum(trace, 0) guard and a unit test for it.
    """
    ...


@jax.jit
def optimize_controls(
    initial_controls: jnp.ndarray,
    initial_state: RobotState,
    goal: jnp.ndarray,
    cfg: Config,
) -> jnp.ndarray:
    """
    Run gradient-based MPC optimization to produce an energy-efficient control
    sequence over cfg.horizon steps.

    Uses jax.grad(trajectory_cost) in an iterative descent loop (e.g. gradient
    descent with a fixed learning rate, or optax's Adam). Returns the optimized
    control sequence after a fixed number of gradient steps (not until
    convergence — fixed iteration count is required for jax.jit compatibility).

    Decorated with @jax.jit: the first call will trigger XLA compilation
    (~seconds). Subsequent calls with the same argument shapes reuse the
    compiled kernel (~milliseconds).

    Args:
        initial_controls: jnp.ndarray shape (cfg.horizon, 3). Warm-start
                          control sequence, typically the shifted solution from
                          the previous timestep or initialize_control_sequence.
        initial_state:    Current RobotState. Used as the fixed starting point
                          for the rollout; not differentiated through.
        goal:             jnp.ndarray shape (2,). Target position.
        cfg:              Config. Key fields:
                          - cfg.horizon: determines shape of controls.
                          All trajectory_cost weight fields are forwarded.

    Returns:
        jnp.ndarray: Optimized control sequence, shape (cfg.horizon, 3).
                     The pulse dimension (index 2) is still continuous [0, 1].
                     Call relaxed_to_binary_pulses before executing in simulation.

    TDD notes:
        - Assert output shape == input shape (optimizer is shape-preserving).
        - Assert trajectory_cost(output) <= trajectory_cost(initial_controls)
          (optimization improves or maintains cost — not guaranteed with a
          fixed step count but should hold for well-tuned learning rate).
        - Compile-time test: call jax.make_jaxpr(optimize_controls)(...)  and
          assert the jaxpr compiles without error.
        - Recompilation test: call twice with identical shapes and assert
          second call is significantly faster (jit cache hit).
        - Assert that with cfg.sensing_weight set to 1e9, all pulse values in
          the output are < binary threshold (very expensive sensing is avoided).
        - Assert that with a goal directly ahead and no obstacles, the optimized
          forward control is positive (robot moves toward goal).

    ⚠️  Gotchas:
        - @jax.jit requires all arguments to be JAX arrays or static Python
          scalars. Passing cfg as a Python dataclass works only if JAX can
          treat it as a pytree. Register Config as a JAX pytree, or pass only
          the scalar fields needed by trajectory_cost.
        - Fixed iteration count means the optimizer may not converge in complex
          scenes. The number of gradient steps is a critical hyperparameter:
          too few → poor control; too many → simulation runs slower than
          real-time. Profile and document the chosen value.
        - The learning rate is not in Config yet. It should be, so it can be
          swept in Nix mission variations. Hard-coded learning rates are a
          common source of brittle optimization.
        - This function is called every simulation step inside lax.scan. Because
          it is itself @jax.jit, nesting jit inside scan is legal but can
          produce surprising recompilation behaviour if the inner jit sees
          different abstract shapes. Test with jax.disable_jit() to verify
          correctness before enabling compilation.
    """
    ...


def relaxed_to_binary_pulses(
    optimized_controls: jnp.ndarray,
    threshold: float,
) -> jnp.ndarray:
    """
    Convert the continuous pulse dimension of an optimized control sequence to
    hard binary values (0.0 or 1.0) by thresholding.

    The optimizer works in a relaxed continuous space (pulse ∈ [0, 1]) to allow
    gradient flow. Before executing controls in the simulation, fractional pulse
    values must be committed to a binary decision: either pay the full
    pulse_energy_cost and receive sensor data, or pay nothing and receive nothing.

    Args:
        optimized_controls: jnp.ndarray shape (horizon, 3). The output of
                            optimize_controls. Only the pulse column (index 2)
                            is modified; forward and turn pass through unchanged.
        threshold:          float in (0, 1). Pulse values >= threshold become 1.0;
                            values < threshold become 0.0. The canonical value
                            is 0.5 (midpoint), but it should be tunable —
                            lower threshold → more pulses (higher recall);
                            higher threshold → fewer pulses (higher precision).

    Returns:
        jnp.ndarray: Shape (horizon, 3), dtype float32. Identical to input
                     except pulse column is strictly in {0.0, 1.0}.

    TDD notes:
        - Assert output shape == input shape.
        - Assert pulse column contains only {0.0, 1.0} values.
        - Assert forward and turn columns are bit-for-bit identical to input.
        - Boundary test: pulse == threshold exactly should map to 1.0 (>=).
          Document this convention and test it.
        - Assert that a pulse column of all-zeros maps to all-zeros (no
          spurious triggers).
        - Assert that a pulse column of all-ones maps to all-ones.
        - "Zombie pulse" test: assert that a pulse value of 0.0001 maps to 0.0,
          not 1.0 (the primary motivation for this function).
        - Parametrise over threshold values [0.1, 0.5, 0.9] and verify
          monotonic relationship: lower threshold → at least as many pulses.

    ⚠️  Gotchas:
        - "Zombie pulses" are the key hazard: optimizer values like 1e-4 are
          essentially zero intent to sense, but without thresholding they will
          debit pulse_energy_cost (15× the drive cost) every step, draining
          the battery with no information gain. Always call this function before
          passing controls to simulation_step.
        - The threshold is not in Config yet. Add it as cfg.pulse_threshold so
          it can be varied across Nix mission runs. Testing the effect of
          threshold on the Information Gain vs. Energy Drain curve is one of the
          core experimental axes.
        - jnp.where(pulse >= threshold, 1.0, 0.0) is the correct
          implementation — it is differentiable via straight-through estimation
          if needed, but note that gradients through jnp.where are zero at the
          boundary, which is fine here since this function is called *after*
          optimization, not during it.
    """
    ...


def extract_first_control(
    optimized_controls: jnp.ndarray,
) -> Control:
    """
    Implement the MPC receding-horizon policy: extract only the first step's
    control from the optimized sequence for immediate execution.

    The MPC paradigm plans cfg.horizon steps ahead but executes only the first
    action, then re-optimizes at the next timestep with updated state. This
    function performs that extraction and packages the result as a typed Control
    struct, applying actuator range clamping to respect the car.xml limits:
        forward ∈ [-1, 1]  (motor "forward" tendon, ctrlrange="-1 1")
        turn    ∈ [-1, 1]  (motor "turn" tendon, ctrlrange="-1 1")
        pulse   ∈ {0, 1}   (binary after relaxed_to_binary_pulses)

    Args:
        optimized_controls: jnp.ndarray shape (horizon, 3). The output of
                            relaxed_to_binary_pulses (pulse column must already
                            be binary before calling this function).

    Returns:
        Control: A typed struct with fields forward, turn, pulse populated
                 from optimized_controls[0]. All values are clamped to their
                 physical ranges.

    TDD notes:
        - Assert output forward ∈ [-1, 1] for any float32 input (clamp works).
        - Assert output turn ∈ [-1, 1] for any float32 input.
        - Assert output pulse ∈ {0.0, 1.0} (binary — will fail if called before
          relaxed_to_binary_pulses; test that contract explicitly).
        - Assert that only row 0 is used: pass a sequence where row 0 is
          [0.5, -0.3, 1.0] and row 1 is [1.0, 1.0, 0.0], assert the returned
          Control matches row 0.
        - Assert return type is Control (not a raw ndarray) — the simulation
          loop depends on the typed fields.

    ⚠️  Gotchas:
        - Call order dependency: this function must be called after
          relaxed_to_binary_pulses, not before. If called on raw optimizer
          output, the pulse field will be a float (e.g. 0.73) rather than
          binary, and simulation_step will incorrectly charge a fractional
          pulse cost. Consider asserting jnp.isin(pulse, [0.0, 1.0]) here.
        - The ctrlrange in car.xml is [-1, 1] for both actuators. Clamping here
          is a safety net, not a substitute for the optimizer respecting bounds.
          If the optimizer consistently saturates against ±1, it is a signal
          that the control_weight in trajectory_cost is too low.
        - Horizon shift: the remaining controls[1:] should be saved and used
          as the warm-start for the next optimize_controls call. That
          responsibility lies in simulation_step, not here — but this function
          is the natural extraction point, so consider returning (control,
          controls[1:]) as a tuple to make the warm-start pattern explicit.
    """
    ...