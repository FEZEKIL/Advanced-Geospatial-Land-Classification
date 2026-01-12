"""
Training script for the satellite image classifier
This simulates training on satellite imagery datasets like EuroSAT
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from model import SatelliteClassifier, CLASS_NAMES
import os

def generate_synthetic_satellite_data(num_samples=1000):
    """
    Generate synthetic satellite-like images for training
    This simulates different land types for training purposes
    """
    images = []
    labels = []
    
    for i in range(num_samples):
        # Randomly select a class
        class_idx = np.random.randint(0, len(CLASS_NAMES))
        class_name = CLASS_NAMES[class_idx]
        
        # Generate synthetic image based on class characteristics
        img = np.random.rand(224, 224, 3).astype(np.float32)
        
        if class_name == "Forest":
            # Green dominant for forests
            img[:, :, 0] = np.random.beta(2, 5, (224, 224)) * 0.6  # Red
            img[:, :, 1] = np.random.beta(5, 2, (224, 224)) * 0.9  # Green
            img[:, :, 2] = np.random.beta(2, 4, (224, 224)) * 0.7  # Blue
        elif class_name == "Water Body":
            # Blue dominant for water
            img[:, :, 0] = np.random.beta(2, 5, (224, 224)) * 0.3  # Red
            img[:, :, 1] = np.random.beta(2, 4, (224, 224)) * 0.4  # Green
            img[:, :, 2] = np.random.beta(5, 2, (224, 224)) * 0.9  # Blue
        elif class_name == "Urban Area":
            # More balanced, varied urban textures
            img[:, :, 0] = np.random.beta(3, 3, (224, 224)) * 0.8  # Red
            img[:, :, 1] = np.random.beta(3, 3, (224, 224)) * 0.7  # Green
            img[:, :, 2] = np.random.beta(3, 3, (224, 224)) * 0.6  # Blue
        elif class_name == "Agricultural Land":
            # Yellow/green mix for crops
            img[:, :, 0] = np.random.beta(4, 3, (224, 224)) * 0.8  # Red
            img[:, :, 1] = np.random.beta(4, 3, (224, 224)) * 0.9  # Green
            img[:, :, 2] = np.random.beta(3, 4, (224, 224)) * 0.6  # Blue
        elif class_name == "Barren/Land":
            # Brown/tan for barren land
            img[:, :, 0] = np.random.beta(4, 3, (224, 224)) * 0.7  # Red
            img[:, :, 1] = np.random.beta(3, 4, (224, 224)) * 0.6  # Green
            img[:, :, 2] = np.random.beta(2, 4, (224, 224)) * 0.5  # Blue
        
        images.append(img)
        labels.append(class_idx)
    
    return np.array(images), np.array(labels)

def train_model(epochs=10, batch_size=16, save_path="satellite_classifier.pth"):
    """
    Train the satellite classifier model
    """
    print("Generating synthetic satellite data...")
    X_train, y_train = generate_synthetic_satellite_data(num_samples=1000)
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train).permute(0, 3, 1, 2)  # NCHW format
    y_train_tensor = torch.LongTensor(y_train)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model, loss function, and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = SatelliteClassifier(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    model.train()
    losses = []
    
    print("Starting training...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_idx, (data, target) in enumerate(dataloader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    # Save the trained model
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    
    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig('training_curve.png')
    plt.show()
    
    return model

if __name__ == "__main__":
    print("Training Satellite Image Classifier")
    print("="*40)
    print("Classes:", CLASS_NAMES)
    print()
    
    trained_model = train_model(epochs=15, save_path="satellite_classifier.pth")
    print("Training completed successfully!")