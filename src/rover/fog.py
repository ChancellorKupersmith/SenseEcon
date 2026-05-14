# fog.py
"""
Purpose:
    Manages the spatial observability (the "Fog of War" grid).
Function:
    Maps continuous robot positions to discrete grid cells to "reveal" the world.
TDD Goal:
    Verify that reveal_cells only affects a radius around the robot and doesn't
    "leak" visibility to the entire map.
⚠️ Gotchas:
    Index Out of Bounds: When the robot approaches the edge of the map_size,
    ensure the fog-reveal logic doesn't attempt to access grid[-1, 500].
    Float-to-Int: JAX floor/ceil operations during grid mapping can be tricky
    near cell boundaries.
"""

import jax.numpy as jnp


def initialize_fog_grid(
    map_size: int,
) -> jnp.ndarray:
    """
    Allocate and return a fully-occluded fog-of-war grid for a new mission.

    The fog grid is a 2D float32 array where each cell represents the
    observability of a region of the world:
        1.0 = fully occluded (never revealed / "fog")
        0.0 = fully revealed (seen by at least one sensor pulse)

    All cells start at 1.0. Cells are revealed by reveal_cells when the robot
    fires a sensor pulse. Once revealed, cells stay revealed for the duration
    of the mission (fog does not re-cover revealed areas in the current model).

    Args:
        map_size: int. Side length of the square grid in pixels/cells.
                  Each cell corresponds to a world-frame region of
                  (world_extent / map_size) metres on each side. The cell size
                  must be documented alongside this constant — the mapping is
                  implicit and used in reveal_cells and update_fog_of_war.
                  From CONFIG: map_size=128.

    Returns:
        jnp.ndarray: Shape (map_size, map_size), dtype float32, all values 1.0.

    TDD notes:
        - Assert output shape is (map_size, map_size).
        - Assert all values are exactly 1.0 (fully occluded at initialization).
        - Assert dtype is float32.
        - Assert visible_fraction(initialize_fog_grid(n)) == 0.0 (nothing is
          visible at the start).
        - Parametrise over map_size values [8, 64, 128, 256] to confirm no
          allocation edge cases.

    ⚠️  Gotchas:
        - jnp.ones((map_size, map_size)) defaults to float32 on most JAX
          backends, but explicitly pass dtype=jnp.float32 to be safe — the
          downstream jnp.where operations in reveal_cells expect float32 inputs.
        - map_size must be consistent with cfg.map_size everywhere. If
          initialize_fog_grid is called with a hardcoded integer instead of
          cfg.map_size, the grid will be the wrong size for reveal_cells, which
          uses cfg.pulse_radius / cell_size to compute reveal radius in cells.
        - The correspondence between map_size pixels and world metres is not
          encoded in the array itself. This is a latent contract between this
          function, reveal_cells, update_fog_of_war, and initialize_world.
          A constants.py file with CELL_SIZE_METRES = WORLD_EXTENT / map_size
          would make this explicit and reduce the risk of silent mismatch.
    """
    ...


def reveal_cells(
    fog_grid: jnp.ndarray,
    center: jnp.ndarray,
    radius: float,
) -> jnp.ndarray:
    """
    Set all fog grid cells within `radius` of `center` to 0.0 (fully revealed).

    This is the canonical fog-reveal operation. Unlike update_fog_of_war in
    sensing.py (which supports partial reveals scaled by pulse_strength), this
    function performs a binary full reveal: cells are either inside the radius
    (→ 0.0) or outside (→ unchanged). It is called from simulation.py at the
    end of a sensor pulse step.

    Reveal logic (vectorized, jit-compatible):
        ys, xs = jnp.meshgrid(jnp.arange(H), jnp.arange(W), indexing='ij')
        cell_centers_world = (jnp.stack([xs, ys], axis=-1) + 0.5) * cell_size
        dist = jnp.linalg.norm(cell_centers_world − center, axis=-1)
        fog_grid = jnp.where(dist <= radius, 0.0, fog_grid)

    Args:
        fog_grid: jnp.ndarray shape (map_size, map_size), dtype float32.
                  Current fog state. Values in [0, 1].
        center:   jnp.ndarray shape (2,). World-frame [x, y] position of the
                  reveal center — typically the robot's current GPS position.
                  Must be in the same coordinate system as the grid's world
                  mapping (see initialize_fog_grid gotchas).
        radius:   float. Reveal radius in world-frame metres. Typically
                  cfg.pulse_radius. Cells within this distance of center are
                  fully revealed; cells outside are unchanged.

    Returns:
        jnp.ndarray: Updated fog grid, shape (map_size, map_size). Cells within
                     radius are 0.0; all other cells are unchanged. Output is
                     always non-negative (no cell goes below 0.0).

    TDD notes:
        - Assert output shape == input shape.
        - Assert all output values are in [0, 1].
        - Core radius test: place center at grid center, use radius=2.0 world
          metres. Assert all cells whose world-frame centers are within 2.0 m
          are 0.0 and all cells outside 2.0 m are 1.0 (on a freshly initialized
          grid).
        - Assert visible_fraction(output) >= visible_fraction(input) (cells
          are never re-fogged by this function).
        - Idempotency test: calling reveal_cells twice at the same center/radius
          produces the same output as calling once (revealing already-revealed
          cells is a no-op).
        - Edge/corner boundary test: center=(0, 0) (world origin, which may be
          a grid corner), radius=1.0 — assert no IndexError and the correct
          partial circle is revealed.
        - Assert that cells outside the radius but adjacent to the boundary
          are NOT revealed (no "leakage" — the primary TDD goal from the
          module docstring).

    ⚠️  Gotchas:
        - The radius must be converted from world metres to grid cells before
          the distance comparison. Use: radius_cells = radius / cell_size_metres.
          Forgetting this conversion makes the reveal radius either the size of
          a single pixel (if radius is in metres and cell_size < 1) or the
          entire map (if radius is in cells and cell_size is large).
        - Center may be outside the grid if the robot wanders outside the map
          boundary (possible with a freejoint and no world boundary colliders
          in car.xml). Use jnp.clip to clamp center to the map extent before
          computing distances — this produces a degenerate (edge-clamped) reveal
          rather than an error.
        - Float-to-int boundary cells: a cell exactly at distance == radius
          should be revealed (use <= not <). Test the exact boundary case with
          a cell whose center is precisely at the reveal radius.
        - When the robot is near the map edge, the meshgrid-based distance
          computation is still safe (no actual cell indexing), but the revealed
          circle will be clipped to the grid extent. This is correct behaviour
          but should be asserted: no cells outside [0, map_size-1] are written.
        - Using indexing='ij' vs. 'xy' in jnp.meshgrid changes whether axis 0
          corresponds to rows (y) or columns (x). Use 'ij' consistently with
          the convention that grid[row, col] = grid[y_cell, x_cell], and
          document this convention. Swapping axes silently reveals the wrong
          region of the fog grid.
    """
    ...


def visible_fraction(
    fog_grid: jnp.ndarray,
) -> float:
    """
    Compute the fraction of the map that has been revealed by sensor pulses.

    visible_fraction = (number of cells with value < 0.5) / total_cells
                     = 1 − mean(fog_grid)   [for binary {0, 1} grids]

    This scalar is:
        - The primary spatial coverage metric in analytics.mission_summary.
        - The y-axis of the "Information Gain vs. Energy Drain" curve: each
          data point plots (cumulative_energy_spent, visible_fraction).
        - A soft terminal-condition signal (mission may be considered successful
          at visible_fraction >= coverage_target).
        - The denominator proxy for the "Fog of War" visualization in the
          animation — used to tint the overlay colour.

    Args:
        fog_grid: jnp.ndarray shape (map_size, map_size), dtype float32.
                  Values nominally in {0.0, 1.0} for binary reveals, but may
                  be in [0, 1] if partial reveals from update_fog_of_war are
                  used. Both cases are handled correctly by the mean formula.

    Returns:
        float: Scalar in [0, 1]. 0.0 means fully occluded (no pulses fired);
               1.0 means the entire map has been revealed. For a mission that
               covers only the robot's path, typical values will be in [0.05, 0.3].

    TDD notes:
        - Assert visible_fraction(jnp.ones((n, n))) == 0.0 (fully occluded).
        - Assert visible_fraction(jnp.zeros((n, n))) == 1.0 (fully revealed).
        - Assert visible_fraction(0.5 * jnp.ones((n, n))) == 0.5 (uniform
          partial reveal — valid for the partial-reveal formulation).
        - After one reveal_cells call on a fresh grid, assert visible_fraction
          equals the geometric area of the reveal circle divided by map area
          (within float32 rounding): π * (radius_cells)² / map_size².
        - Assert visible_fraction is monotonically non-decreasing across a
          sequence of reveal_cells calls (fog never goes up during a mission).

    ⚠️  Gotchas:
        - The formula 1 − mean(fog_grid) assumes fog values of 1.0 = occluded
          and 0.0 = revealed. If the convention is inverted anywhere in the
          codebase (0.0 = occluded, 1.0 = revealed), this function returns
          1 − correct_value. Double-check the convention in initialize_fog_grid
          and assert it in the doctest.
        - For partial-reveal grids (values in [0, 1]), the threshold for
          "visible" is ambiguous. The mean formula treats a 0.5-value cell as
          50% visible, which is a reasonable continuous interpretation but
          differs from the binary threshold used in reveal_cells. Document
          which interpretation is canonical.
        - jnp.mean returns a jnp scalar under jit. If this value is used in a
          Python if statement (e.g. `if visible_fraction(grid) > 0.8:`), it
          will raise a ConcretizationTypeError inside jit. Evaluate
          visible_fraction outside jit boundaries or use jax.lax.cond.
        - On a (128, 128) float32 grid, jnp.mean involves 16,384 additions.
          Under float32, sum accumulation can lose precision for near-zero
          or near-one inputs. Use jnp.float64 for final analytics reporting
          if precision matters there, while keeping float32 for in-simulation
          calls.
    """
    ...