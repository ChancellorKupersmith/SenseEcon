# architecture.py
"""
Purpose: 
    Defines the immutable data contracts for the entire economy.
    It ensures every function in the pipeline has a strictly typed "single source of truth."
Function: 
    Provides NamedTuple structures for the Agent's belief, the World's state, and the metabolic Config.
TDD Goal: 
    Test that Config parameters are within physical bounds (e.g., $dt > 0$) 
    and that state transitions do not change the underlying type of the NamedTuple.
⚠️ Gotchas:
    Shape Mismatch: JAX is strict about array shapes. Ensure position and velocity are consistently 1D or 2D across the codebase.
    Immutability: You cannot modify a RobotState attribute directly. You must use state._replace(battery=new_val).
"""

from typing import NamedTuple
import jax.numpy as jnp


class Config(NamedTuple):
    dt: float
    horizon: int

    state_weight: float
    control_weight: float
    sensing_weight: float
    uncertainty_weight: float
    information_weight: float
    drift_weight: float
    time_weight: float

    battery_capacity: float
    pulse_energy_cost: float
    drive_energy_cost: float
    idle_energy_cost: float

    uncertainty_growth: float
    process_noise: float

    map_size: int
    pulse_radius: float

    max_steps: int
    rollout_population: int


class BeliefState(NamedTuple):
    mean: jnp.ndarray
    covariance: jnp.ndarray
    latent_drift: jnp.ndarray


class RobotState(NamedTuple):
    position: jnp.ndarray
    velocity: jnp.ndarray
    heading: float

    belief: BeliefState

    battery: float
    cumulative_energy: float
    cumulative_distance: float

    timestep: int


class Observation(NamedTuple):
    gps: jnp.ndarray
    imu: jnp.ndarray
    rangefinder: jnp.ndarray


class Control(NamedTuple):
    throttle: float
    steering: float

    # relaxed sensing variable in [0,1]
    pulse: float


class WorldState(NamedTuple):
    occupancy_grid: jnp.ndarray
    fog_grid: jnp.ndarray
    goal: jnp.ndarray