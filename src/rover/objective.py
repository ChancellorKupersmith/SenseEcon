# objective.py

import jax.numpy as jnp

from architecture import (
    RobotState,
    Control,
    Config,
)


def tracking_error(
    position: jnp.ndarray,
    goal: jnp.ndarray,
) -> float:
    ...


def control_effort(
    control: Control,
) -> float:
    ...


def sensing_cost(
    pulse: float,
    cfg: Config,
) -> float:
    ...


def uncertainty_cost(
    covariance: jnp.ndarray,
) -> float:
    ...


def information_value(
    information_gain: float,
    cfg: Config,
) -> float:
    ...


def drift_penalty(
    latent_drift: jnp.ndarray,
    cfg: Config,
) -> float:
    ...


def opportunity_cost(
    timestep: int,
    cfg: Config,
) -> float:
    ...


def metabolic_objective(
    state: RobotState,
    control: Control,
    goal: jnp.ndarray,
    information_gain: float,
    cfg: Config,
) -> float:
    ...