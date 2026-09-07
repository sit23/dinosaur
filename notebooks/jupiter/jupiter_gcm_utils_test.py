"""Tests for jupiter_gcm_utils.py.

Run with: pytest notebooks/jupiter/jupiter_gcm_utils_test.py -q
(from the dinosaur repo root, `dino` conda env).
"""
import tempfile

import dinosaur
import jax.numpy as jnp
import pytest

import jupiter_gcm_utils as jgu

units = dinosaur.scales.units


def _tiny_coords(scale_heights):
  horizontal = dinosaur.spherical_harmonic.Grid.T21()
  vertical = dinosaur.sigma_coordinates.SigmaCoordinates.equidistant_log(
      8, scale_heights
  )
  return dinosaur.coordinate_systems.CoordinateSystem(
      horizontal=horizontal, vertical=vertical
  )


def _run_one_chunk(output_dir, scale_heights, resume=True):
  coords = _tiny_coords(scale_heights)
  physics_specs = dinosaur.primitive_equations.PrimitiveEquationsSpecs.from_si()
  p0 = 25e5 * units.pascal
  state, ref_temps, orography = jgu.initial_state(coords, physics_specs, p0=p0)
  equations = jgu.build_model_equations(
      'held_suarez', coords, physics_specs, ref_temps, orography, p0
  )
  return jgu.run_integration_chunked(
      equations,
      coords,
      physics_specs,
      state,
      ref_temps,
      output_dir=output_dir,
      exp_name='tiny',
      dt_si=1 * units.hour,
      save_every=1 * units.day,
      checkpoint_every=1 * units.day,
      total_time=1 * units.day,
      filter_type='per_field_diffusion',
      resume=resume,
  )


def test_resume_with_matching_vertical_grid_succeeds():
  with tempfile.TemporaryDirectory() as tmp_dir:
    _run_one_chunk(tmp_dir, scale_heights=6)
    # Same SCALE_HEIGHTS, same layer count -- checkpoint already covers the
    # single requested chunk, so this should just return without error.
    _run_one_chunk(tmp_dir, scale_heights=6)


def test_resume_with_different_vertical_grid_raises():
  with tempfile.TemporaryDirectory() as tmp_dir:
    _run_one_chunk(tmp_dir, scale_heights=6)
    # Same layer *count* (8) but different SCALE_HEIGHTS -> different sigma
    # boundaries. Before the `vertical_boundaries` fingerprint fix, this
    # would silently resume the mismatched checkpoint instead of raising.
    with pytest.raises(ValueError, match='vertical_boundaries'):
      _run_one_chunk(tmp_dir, scale_heights=11)


def test_all_finite_true_for_finite_pytree():
  pytree = {'a': jnp.array([1.0, 2.0, 3.0]), 'b': (jnp.zeros(4), jnp.ones(4))}
  assert jgu._all_finite(pytree) is True


def test_all_finite_false_for_nan():
  pytree = {'a': jnp.array([1.0, float('nan'), 3.0])}
  assert jgu._all_finite(pytree) is False


def test_all_finite_false_for_inf_in_nested_leaf():
  pytree = {'a': jnp.ones(3), 'b': (jnp.zeros(2), jnp.array([0.0, float('inf')]))}
  assert jgu._all_finite(pytree) is False


def test_all_finite_true_for_empty_pytree():
  assert jgu._all_finite({}) is True
