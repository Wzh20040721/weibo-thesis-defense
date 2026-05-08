"""Model layer - model factory and training utilities."""

from .model_factory import (
    create_model,
    get_available_models,
    ModelFactory,
    BinaryClassificationModel,
)
from .training import train_model, predict
# New model trainer for original models A-H
from .model_trainer import (
    TrainedModel,
    MODEL_CONFIGS,
    create_trainer,
    train_model_suite_v2,
    train_model,
)

__all__ = [
    "create_model",
    "get_available_models",
    "ModelFactory",
    "BinaryClassificationModel",
    "train_model",
    "predict",
    # New A-H model suite
    "TrainedModel",
    "MODEL_CONFIGS",
    "create_trainer",
    "train_model_suite_v2",
]
