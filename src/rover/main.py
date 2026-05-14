# main.py

from architecture import Config
from mission import initialize_world, initialize_robot
from simulation import run_simulation
from analytics import mission_summary


CONFIG = Config(
    dt=0.05,
    horizon=32,
    state_weight=5.0,
    control_weight=0.2,
    sensing_weight=10.0,
    uncertainty_weight=3.0,
    information_weight=2.0,
    drift_weight=4.0,
    time_weight=0.01,
    battery_capacity=1000.0,
    pulse_energy_cost=15.0,
    drive_energy_cost=0.1,
    idle_energy_cost=0.01,
    uncertainty_growth=0.02,
    process_noise=0.01,
    map_size=128,
    pulse_radius=8.0,
    max_steps=4096,
    rollout_population=256,
)


def main() -> None:
    """
    Entry point for a single Sensing Economy mission run.

    Orchestrates the full mission lifecycle in four sequential phases:
        1. World initialization   — seeds the environment, obstacles, goal position,
                                    and fog-of-war bitmap from CONFIG.
        2. Robot initialization   — constructs the initial RobotState (pose, velocity,
                                    belief, and full battery).
        3. Simulation loop        — advances physics, MPC decisions, and battery
                                    accounting until a terminal condition fires.
        4. Analytics summary      — prints / persists the Efficiency Score and
                                    Info-Gain vs. Energy-Drain curves for this run.

    This function is intentionally stateless at the call-site: all configuration
    lives in the module-level CONFIG constant, so the call signature is
    parameter-free and the run is fully reproducible given a fixed PRNG seed
    embedded in CONFIG.

    TDD notes:
        - Unit-test each phase in isolation; mock the four imported callables and
          assert they are each called exactly once with the expected arguments.
        - Integration smoke-test: call main() with a minimal CONFIG
          (max_steps=4, map_size=8, rollout_population=2) and assert it returns
          without raising.

    ⚠️  Gotchas:
        - CONFIG is a module-level singleton. Tests that mutate CONFIG fields
          (e.g. to inject a deterministic PRNG key) must restore the original
          value in teardown, or use monkeypatching, to avoid cross-test
          contamination.
        - run_simulation() is expected to be the only call that is
          computationally expensive. If main() ever becomes async or
          multi-process, the analytics phase must be gated on simulation
          completion — do not pipeline them.
        - mission_summary() currently takes no arguments and presumably reads
          from a shared results store written by run_simulation(). If that
          contract changes, main() is the integration point that will silently
          break first.
    """
    world_init_state = initialize_world(cfg=CONFIG)
    robot_init_state = initialize_robot(cfg=CONFIG)
    run_simulation(initial_state=robot_init_state, world=world_init_state, cfg=CONFIG)
    mission_summary()
    ...


if __name__ == "__main__":
    main()