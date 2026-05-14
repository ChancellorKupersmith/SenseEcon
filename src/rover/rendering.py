# rendering.py

import matplotlib.pyplot as plt

from architecture import (
    RobotState,
    WorldState,
)


def render_world(
    world: WorldState,
    state: RobotState,
):
    ...


def render_fog_of_war(
    fog_grid,
):
    ...


def render_battery_bar(
    battery: float,
    capacity: float,
):
    ...


def render_information_vs_energy(
    information_history,
    energy_history,
):
    ...


def render_covariance_trace(
    trace_history,
):
    ...


def render_efficiency_score(
    score: float,
):
    ...