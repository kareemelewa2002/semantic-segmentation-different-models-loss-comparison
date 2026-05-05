from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.config import AssignmentConfig
from src.losses import preprocess_distance_maps


class OxfordPetSegDataset(Dataset):
    def __init__(self, root: str, image_size: Tuple[int, int], for_hausdorff: bool = False) -> None:
        self.base = OxfordIIITPet(root=root, split="trainval", target_types="segmentation", download=True)
        self.image_size = image_size
        self.for_hausdorff = for_hausdorff

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, msk = self.base[idx]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if not isinstance(msk, Image.Image):
            msk = Image.fromarray(np.asarray(msk))

        img = TF.resize(img, self.image_size, interpolation=InterpolationMode.BILINEAR)
        msk = TF.resize(msk, self.image_size, interpolation=InterpolationMode.NEAREST)

        img_t = TF.to_tensor(img).float()
        msk_np = np.array(msk, dtype=np.uint8)
        # Oxford trimap: 1=pet, 2=background, 3=outline. Keep pet+outline as foreground.
        bin_mask = ((msk_np == 1) | (msk_np == 3)).astype(np.float32)
        msk_t = torch.from_numpy(bin_mask).unsqueeze(0).float()
        if self.for_hausdorff:
            return img_t, preprocess_distance_maps(msk_t.unsqueeze(0)).squeeze(0)
        return img_t, msk_t


def get_dataset_splits(cfg: AssignmentConfig) -> Dict[str, np.ndarray]:
    if cfg.dataset_name != "oxford_pet":
        raise ValueError("This project is locked to Oxford-IIIT Pet for assignment compliance.")
    base_ds = OxfordPetSegDataset(root=str(cfg.data_path), image_size=cfg.image_size, for_hausdorff=False)

    if len(base_ds) < cfg.min_samples:
        raise ValueError(
            f"Dataset has {len(base_ds)} samples, but assignment requires minimum {cfg.min_samples}. "
            "Increase data or lower min_samples only if explicitly approved."
        )

    idx = np.arange(len(base_ds))
    # Use a fixed random subset of 1000+ samples to match assignment minimum while keeping runtime practical.
    if len(idx) > cfg.min_samples:
        rng = np.random.default_rng(cfg.seed)
        idx = np.sort(rng.choice(idx, size=cfg.min_samples, replace=False))
    train_idx, tmp_idx = train_test_split(idx, test_size=0.30, random_state=cfg.seed, shuffle=True)
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.50, random_state=cfg.seed, shuffle=True)

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def build_tf_datasets(split: Dict[str, np.ndarray], cfg: AssignmentConfig, for_hausdorff: bool = False) -> Dict[str, DataLoader]:
    ds = OxfordPetSegDataset(root=str(cfg.data_path), image_size=cfg.image_size, for_hausdorff=for_hausdorff)
    return {
        "train": DataLoader(Subset(ds, split["train_idx"].tolist()), batch_size=cfg.batch_size, shuffle=True),
        "val": DataLoader(Subset(ds, split["val_idx"].tolist()), batch_size=cfg.batch_size, shuffle=False),
        "test": DataLoader(Subset(ds, split["test_idx"].tolist()), batch_size=cfg.batch_size, shuffle=False),
    }
