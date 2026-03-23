import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple


class DrivingDataset(Dataset):
    """
    Dataset class that loads data from multiple dataset folders.
    Each folder should contain an 'images' subfolder and a 'labels.csv' file.
    """
    
    def __init__(
        self, 
        dataset_paths: List[str],
        augment: bool = False,
        img_height: int = 66,
        img_width: int = 200,
        crop_top_ratio: float = 0.4
    ):
        """
        Args:
            dataset_paths: List of paths to dataset folders
            augment: Whether to apply data augmentation
            img_height: Target image height
            img_width: Target image width
            crop_top_ratio: Ratio of top portion to crop out
        """
        self.dataset_paths = [Path(p) for p in dataset_paths]
        self.augment = augment
        self.img_height = img_height
        self.img_width = img_width
        self.crop_top_ratio = crop_top_ratio
        
        # Load all data from all datasets
        self.data = []
        self._load_all_datasets()
        
        print(f"Loaded {len(self.data)} samples from {len(dataset_paths)} datasets")
    
    def _load_all_datasets(self):
        """Load data from all dataset folders"""
        for dataset_path in self.dataset_paths:
            csv_path = dataset_path / "labels.csv"
            images_path = dataset_path / "images"
            
            if not csv_path.exists():
                print(f"Warning: {csv_path} not found, skipping...")
                continue
            
            if not images_path.exists():
                print(f"Warning: {images_path} not found, skipping...")
                continue
            
            # Load CSV
            df = pd.read_csv(csv_path)
            
            # Add full image paths and dataset info
            for idx, row in df.iterrows():
                img_path = images_path / row['filename']
                if img_path.exists():
                    self.data.append({
                        'image_path': str(img_path),
                        'steering': float(row['steering']),
                        'prev_steering': float(row['prev_steering']),
                        'dataset': dataset_path.name
                    })
                else:
                    print(f"Warning: Image {img_path} not found, skipping...")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def _apply_transforms(self, img: np.ndarray) -> torch.Tensor:
        """Apply preprocessing and optional augmentation to image"""
        
        # Crop top portion (remove ceiling/walls)
        height = img.shape[0]
        crop_y = int(height * self.crop_top_ratio)
        img = img[crop_y:, :]
        
        # Data augmentation (only during training)
        if self.augment:
            # Random brightness adjustment
            if np.random.rand() < 0.5:
                brightness = np.random.uniform(0.8, 1.2)
                img = np.clip(img * brightness, 0, 255).astype(np.uint8)
            
            # Random Gaussian noise
            if np.random.rand() < 0.3:
                noise = np.random.normal(0, 10, img.shape).astype(np.int16)
                img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Resize to target dimensions
        img = cv2.resize(img, (self.img_width, self.img_height))
        
        # Normalize to [0, 1] then to [-1, 1]
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        
        # Convert to tensor and add channel dimension
        img = torch.from_numpy(img).unsqueeze(0)
        
        return img
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            image: Preprocessed grayscale image tensor
            steering: Steering angle
        """
        sample = self.data[idx]
        
        # Load image as grayscale
        img = cv2.imread(sample['image_path'], cv2.IMREAD_GRAYSCALE)
        
        # Apply transforms
        img = self._apply_transforms(img)
        
        # Prepare steering output
        steering = torch.tensor(sample['steering'], dtype=torch.float32)
        
        return img, steering


def create_dataloaders(
    dataset_paths: List[str],
    batch_size: int = 32,
    train_split: float = 0.8,
    num_workers: int = 4,
    img_height: int = 66,
    img_width: int = 200,
    crop_top_ratio: float = 0.4,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders from multiple datasets.
    
    Args:
        dataset_paths: List of paths to dataset folders
        batch_size: Batch size for dataloaders
        train_split: Fraction of data to use for training
        num_workers: Number of worker processes for data loading
        img_height: Target image height
        img_width: Target image width
        crop_top_ratio: Ratio of top portion to crop out (0.4 = remove top 40%)
        seed: Random seed for reproducibility
    
    Returns:
        train_loader, val_loader
    """
    # Create full dataset
    full_dataset = DrivingDataset(
        dataset_paths=dataset_paths,
        augment=False,  # Will be set per split
        img_height=img_height,
        img_width=img_width,
        crop_top_ratio=crop_top_ratio
    )
    
    # Split into train and validation
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=generator
    )
    
    # Set augmentation for train dataset
    train_dataset.dataset.augment = True
    val_dataset.dataset.augment = False
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


# Example usage
if __name__ == "__main__":
    # List of dataset folders
    dataset_folders = [
        "data_run1",
        "data_run2", 
        "data_run3",
    ]
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        dataset_paths=dataset_folders,
        batch_size=32,
        train_split=0.8,
        num_workers=4,
        crop_top_ratio=0.4
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Test loading a batch
    for images, steering in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Steering batch shape: {steering.shape}")
        print(f"Steering range: [{steering.min():.3f}, {steering.max():.3f}]")
        print(f"Image value range: [{images.min():.3f}, {images.max():.3f}]")
        break
