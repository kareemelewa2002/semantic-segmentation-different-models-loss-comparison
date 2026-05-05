from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass
class AssignmentConfig:
    dataset_name: str = "oxford_pet"
    dataset_label: str = "Oxford-IIIT Pet"
    data_dir: str = "data"
    output_dir: str = "outputs"
    seed: int = 42
    min_samples: int = 1000
    image_size: Tuple[int, int] = (128, 128)
    batch_size: int = 16
    epochs: int = 20
    early_stopping_patience: int = 5
    learning_rate: float = 1e-3
    min_delta: float = 1e-4
    alpha_combined: float = 0.5
    beta_combined: float = 0.5
    max_visual_examples: int = 3

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)
