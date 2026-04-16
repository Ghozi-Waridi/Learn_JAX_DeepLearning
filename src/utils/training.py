"""Training utilities for JAX models"""
import jax
import jax.numpy as jnp
from typing import Dict, Callable, Tuple


def train_step(
    params: Dict[str, jnp.ndarray],
    x: jnp.ndarray,
    y: jnp.ndarray,
    loss_fn: Callable,
    optimizer: object,
    opt_state: object
) -> Tuple[Dict, object, float]:
    """
    Single training step
    
    Args:
        params: Model parameters
        x: Input batch
        y: Target batch
        loss_fn: Loss function
        optimizer: JAX optimizer
        opt_state: Optimizer state
    
    Returns:
        Updated parameters, optimizer state, and loss value
    """
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
    return params, opt_state, loss


def evaluate(
    params: Dict[str, jnp.ndarray],
    x: jnp.ndarray,
    y: jnp.ndarray,
    loss_fn: Callable
) -> float:
    """
    Evaluate model on data
    
    Args:
        params: Model parameters
        x: Input data
        y: Target data
        loss_fn: Loss function
    
    Returns:
        Loss value
    """
    return loss_fn(params, x, y)
