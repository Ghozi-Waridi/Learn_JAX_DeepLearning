"""Evaluation metrics"""
import jax.numpy as jnp


def accuracy(predictions: jnp.ndarray, targets: jnp.ndarray) -> float:
    """Compute classification accuracy"""
    return jnp.mean(jnp.argmax(predictions, axis=-1) == targets)


def mean_squared_error(predictions: jnp.ndarray, targets: jnp.ndarray) -> float:
    """Compute mean squared error"""
    return jnp.mean((predictions - targets) ** 2)


def mean_absolute_error(predictions: jnp.ndarray, targets: jnp.ndarray) -> float:
    """Compute mean absolute error"""
    return jnp.mean(jnp.abs(predictions - targets))
