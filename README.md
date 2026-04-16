# JAX Deep Learning Project

A structured deep learning project template using JAX and other scientific computing libraries.

## Project Structure

```
.
├── src/                      # Source code
│   ├── models/              # Model definitions
│   ├── data/                # Data handling
│   └── utils/               # Utility functions
├── notebooks/               # Jupyter notebooks for exploration
├── scripts/                 # Training and evaluation scripts
├── configs/                 # Configuration files
├── tests/                   # Unit tests
├── data/
│   ├── raw/                # Raw data
│   └── processed/          # Processed data
├── results/                # Training results and checkpoints
├── docs/                   # Documentation
└── README.md              # This file
```

## Directory Descriptions

- **src/**: Main source code package
  - **models/**: Model architecture definitions
  - **data/**: Data loading and preprocessing
  - **utils/**: Training utilities, metrics, and helpers

- **notebooks/**: Jupyter notebooks for experimentation and analysis

- **scripts/**: Command-line scripts for training and evaluation

- **configs/**: Configuration files (YAML, JSON, etc.)

- **tests/**: Unit tests for models and utilities

- **data/**: Data storage
  - **raw/**: Original, immutable data
  - **processed/**: Cleaned and processed data

- **results/**: Model checkpoints and training outputs

- **docs/**: Project documentation

## Getting Started

### Prerequisites

```bash
pip install jax jaxlib numpy pandas matplotlib jupyter
```

### Training a Model

```bash
python scripts/train.py --config configs/config.yaml --epochs 100 --lr 0.001
```

### Running Tests

```bash
python -m pytest tests/
```

## Quick Example

```python
import jax
import jax.numpy as jnp
from src.models.base_model import BaseModel

# Create key
key = jax.random.PRNGKey(0)

# Initialize model
model = BaseModel(key)

# Forward pass
x = jnp.ones((32, 10))  # Batch size 32, feature dim 10
y = model.forward({}, x)
```

## Best Practices

1. **Modularity**: Keep code organized in separate modules
2. **Configuration**: Use config files for hyperparameters
3. **Testing**: Write tests for critical functions
4. **Documentation**: Document complex functions and models
5. **Reproducibility**: Use fixed random seeds for reproducibility

## References

- [JAX Documentation](https://jax.readthedocs.io/)
- [Flax Documentation](https://flax.readthedocs.io/)
- [PyTree Best Practices](https://jax.readthedocs.io/en/latest/pytrees.html)

---

Happy coding! 🚀
