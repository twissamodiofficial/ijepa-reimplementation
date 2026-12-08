"""Replaceable image datasets. No downloading, split generation, or benchmark assumptions."""

import math
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .config import DataConfig, ModelConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class ImageFolderDataset(Dataset):
    """Recursively read unlabelled images, or explicit class subdirectories for a probe."""

    def __init__(self, root, labeled=False, class_to_idx=None):
        if root is None:
            raise ValueError(
                "set data.root or pass --data-root; use configs/smoke.yaml for a dry run"
            )
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise ValueError(f"image root is not a directory: {self.root}")
        self.class_to_idx = None
        if labeled:
            classes = sorted(p.name for p in self.root.iterdir() if p.is_dir())
            if not classes:
                raise ValueError("linear probing expects root/class_name/image files")
            if class_to_idx is None:
                class_to_idx = {name: i for i, name in enumerate(classes)}
            elif set(classes) != set(class_to_idx):
                raise ValueError("probe train/validation/test class directories must match")
            self.class_to_idx = class_to_idx
            self.samples = [
                (path, class_to_idx[name])
                for name in classes
                for path in sorted((self.root / name).rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if any(
                not any(label == index for _, label in self.samples)
                for index in class_to_idx.values()
            ):
                raise ValueError("each class directory must contain at least one image")
        else:
            self.samples = [
                (p, -1)
                for p in sorted(self.root.rglob("*"))
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
        if not self.samples:
            raise ValueError(f"no supported images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return image.convert("RGB"), label


class SyntheticDataset(Dataset):
    """Deterministic class-tinted noise solely for integration checks, never research results."""

    def __init__(self, size, image_size, num_classes, seed):
        self.size, self.image_size, self.num_classes, self.seed = (
            size,
            image_size,
            num_classes,
            seed,
        )
        self.class_to_idx = {str(i): i for i in range(num_classes)}

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(self.seed + index)
        image = torch.rand(3, self.image_size, self.image_size, generator=generator) * 0.3
        label = index % self.num_classes
        image[label % 3] += 0.4 + 0.1 * (label // 3)
        return transforms.functional.to_pil_image(image.clamp(0, 1)), label


class TransformedDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset, self.transform = dataset, transform
        self.class_to_idx = dataset.class_to_idx

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            index, seed = key
            # Deterministic augmentation per sample, independent of worker prefetch/resume.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                image, label = self.dataset[index]
                return self.transform(image), label
        image, label = self.dataset[key]
        return self.transform(image), label


def build_dataset(
    data: DataConfig,
    model: ModelConfig,
    *,
    training=False,
    labeled=False,
    root=None,
    seed=0,
    class_to_idx=None,
):
    if data.kind == "synthetic":
        dataset = SyntheticDataset(
            data.synthetic_size, model.image_size, data.synthetic_classes, seed
        )
    else:
        dataset = ImageFolderDataset(
            root if root is not None else data.root, labeled=labeled, class_to_idx=class_to_idx
        )
    if training:
        resize = transforms.RandomResizedCrop(
            model.image_size, scale=data.crop_scale, interpolation=InterpolationMode.BICUBIC
        )
    else:
        resize = transforms.Compose(
            [
                transforms.Resize(
                    round(model.image_size / 0.875), interpolation=InterpolationMode.BICUBIC
                ),
                transforms.CenterCrop(model.image_size),
            ]
        )
    transform = transforms.Compose(
        [resize, transforms.ToTensor(), transforms.Normalize(data.mean, data.std)]
    )
    return TransformedDataset(dataset, transform)


class StepBatchSampler(Sampler):
    """Infinite shuffled passes; batch number is the only data-stream resume state."""

    def __init__(self, dataset_size, batch_size, seed, start_batch=0):
        if min(dataset_size, batch_size) <= 0 or start_batch < 0:
            raise ValueError("invalid step sampler sizes or start_batch")
        self.size, self.batch_size, self.seed = dataset_size, batch_size, seed
        self.start_batch = start_batch

    def __iter__(self):
        batches_per_pass = math.ceil(self.size / self.batch_size)
        batch = self.start_batch
        previous_pass, order = None, None
        while True:
            current_pass, offset = divmod(batch, batches_per_pass)
            if current_pass != previous_pass:
                generator = torch.Generator().manual_seed(self.seed + current_pass)
                order = torch.randperm(self.size, generator=generator).tolist()
                previous_pass = current_pass
            indices = order[offset * self.batch_size : (offset + 1) * self.batch_size]
            yield [
                (index, self.seed + batch * self.batch_size + pos)
                for pos, index in enumerate(indices)
            ]
            batch += 1


def training_loader(dataset, batch_size, num_workers, seed, start_batch=0, pin_memory=False):
    return DataLoader(
        dataset,
        batch_sampler=StepBatchSampler(len(dataset), batch_size, seed, start_batch),
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(seed),
    )


def evaluation_loader(dataset, batch_size, num_workers, pin_memory=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(0),
    )
