import torch
import torch.nn as nn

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