import torch
import torch.nn as nn
import torch.optim as optim
import os

# Import your dataloader
from dataloader import create_dataloaders
from Network import CNNcar


def train(dataset_paths, epochs=10, batch_size=32, learning_rate=1e-4, save_dir='models'):
    """Main training function"""
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create dataloaders
    print('Loading datasets...')
    train_loader, val_loader = create_dataloaders(
        dataset_paths=dataset_paths,
        batch_size=batch_size,
        train_split=0.8,
        num_workers=4,
        img_height=66,
        img_width=200,
        crop_top_ratio=0.4
    )
    print(f'Training samples: {len(train_loader.dataset)}')
    print(f'Validation samples: {len(val_loader.dataset)}')
    
    # Initialize model
    model = CNNcar().to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_val_loss = float('inf')
    
    # Training loop
    print('\nStarting training...\n')
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs[:, 0], targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                
                outputs = model(images)
                loss = criterion(outputs[:, 0], targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Print progress
        print(f'Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            print(f'  -> Best model saved!')
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    print(f'\nTraining complete! Models saved to {save_dir}')


if __name__ == '__main__':
    # Configure your training here
    dataset_folders = [
        'data',
        'data2',
        'data3',
        'data4'
    ]
    
    train(
        dataset_paths=dataset_folders,
        epochs=20,
        batch_size=32,
        learning_rate=5e-4,
        save_dir='models1'
    )