"""Data loader utilities for JAX"""
import jax.numpy as jnp
from typing import Tuple, Iterator


class DataLoader:
    """Simple data loader for batching data"""
    
    def __init__(self, X: jnp.ndarray, y: jnp.ndarray, batch_size: int = 32, shuffle: bool = True):
        """
        Args:
            X: Input data (N, ...)
            y: Target data (N,)
            batch_size: Batch size
            shuffle: Whether to shuffle data
        """
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = len(X)
        self.indices = jnp.arange(self.num_samples)
    
    def __iter__(self) -> Iterator[Tuple[jnp.ndarray, jnp.ndarray]]:
        """Iterate over batches"""
        indices = self.indices.copy()
        if self.shuffle:
            # Shuffle indices
            indices = jnp.random.permutation(indices)
        
        for i in range(0, self.num_samples, self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            yield self.X[batch_indices], self.y[batch_indices]
