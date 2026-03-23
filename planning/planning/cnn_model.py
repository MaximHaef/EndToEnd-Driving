import torch
import torch.nn as nn
import numpy as np
import cv2
class CNNcar(nn.Module):
    def __init__(self, dropout_rate=0.15):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=2),
            nn.ELU(),
            nn.Dropout2d(0.1),  # Spatial dropout for conv layers
            nn.Conv2d(24, 36, 5, stride=2),
            nn.ELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(36, 48, 5, stride=2),
            nn.ELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(48, 64, 3),
            nn.ELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 64, 3),
        )
        self.dense_layers = nn.Sequential(
            nn.Linear(in_features=1152, out_features=100),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_features=100, out_features=50),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_features=50, out_features=10),
            nn.ELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_features=10, out_features=1)
        )
    
    def forward(self, data):
        output = self.conv_layers(data)
        output = output.view(output.size(0), -1)
        output = self.dense_layers(output)
        return output

def load_model(model_path, device='cuda'):
    """
    Load trained model for inference.
    
    Args:
        model_path: Path to saved model weights (.pth file)
        device: 'cuda' or 'cpu'
    
    Returns:
        Loaded model in eval mode
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Initialize model
    model = CNNcar()
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Set to evaluation mode (important for dropout/batchnorm)
    model.eval()
    model.to(device)
    
    print(f'Model loaded from {model_path}')
    print(f'Using device: {device}')
    
    return model, device

def apply_transforms(img: np.ndarray, target_width = 200, target_height = 66) -> torch.Tensor:
    """Apply preprocessing and optional augmentation to image"""
    
    # Crop top portion (remove ceiling/walls)
    height = img.shape[0]
    crop_top_ratio = 0.4
    crop_y = int(height * crop_top_ratio)
    img = img[crop_y:, :]

    # Resize to target dimensions
    img = cv2.resize(img, (target_width, target_height))
    
    # Normalize to [0, 1] then to [-1, 1]
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    
    # Convert to tensor and add channel dimension
    img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    return img