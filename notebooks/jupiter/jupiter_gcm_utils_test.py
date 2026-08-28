"""Tests for jupiter_gcm_utils.py.

Run with: pytest notebooks/jupiter/jupiter_gcm_utils_test.py -q
(from the dinosaur repo root, `dino` conda env).
"""
import jax.numpy as jnp

import jupiter_gcm_utils as jgu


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
