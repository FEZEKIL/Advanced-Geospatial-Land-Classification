"""
Quick training script for demonstration purposes
Trains the model with fewer samples and epochs for faster results
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from model import SatelliteClassifier, CLASS_NAMES

def generate_minimal_satellite_data(num_samples=50):
    """
    Generate minimal synthetic satellite data for quick training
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
            img[:, :, 0] = np.random.beta(2, 5, (224, 224)) * 0.6
            img[:, :, 1] = np.random.beta(5, 2, (224, 224)) * 0.9
            img[:, :, 2] = np.random.beta(2, 4, (224, 224)) * 0.7
        elif class_name == "Water Body":
            # Blue dominant for water
            img[:, :, 0] = np.random.beta(2, 5, (224, 224)) * 0.3
            img[:, :, 1] = np.random.beta(2, 4, (224, 224)) * 0.4
            img[:, :, 2] = np.random.beta(5, 2, (224, 224)) * 0.9
        elif class_name == "Urban Area":
            # More balanced, varied urban textures
            img[:, :, 0] = np.random.beta(3, 3, (224, 224)) * 0.8
            img[:, :, 1] = np.random.beta(3, 3, (224, 224)) * 0.7
            img[:, :, 2] = np.random.beta(3, 3, (224, 224)) * 0.6
        elif class_name == "Agricultural Land":
            # Yellow/green mix for crops
            img[:, :, 0] = np.random.beta(4, 3, (224, 224)) * 0.8
            img[:, :, 1] = np.random.beta(4, 3, (224, 224)) * 0.9
            img[:, :, 2] = np.random.beta(3, 4, (224, 224)) * 0.6
        elif class_name == "Barren/Land":
            # Brown/tan for barren land
            img[:, :, 0] = np.random.beta(4, 3, (224, 224)) * 0.7
            img[:, :, 1] = np.random.beta(3, 4, (224, 224)) * 0.6
            img[:, :, 2] = np.random.beta(2, 4, (224, 224)) * 0.5
        
        images.append(img)
        labels.append(class_idx)
    
    return np.array(images), np.array(labels)

def quick_train_model(epochs=3, batch_size=8, save_path="satellite_classifier.pth"):
    """
    Quickly train the satellite classifier model with minimal data
    """
    print("Generating minimal satellite data...")
    X_train, y_train = generate_minimal_satellite_data(num_samples=50)
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train).permute(0, 3, 1, 2)  # NCHW format
    y_train_tensor = torch.LongTensor(y_train)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model, loss function, and optimizer
    device = torch.device("cpu")  # Using CPU for consistency
    
    model = SatelliteClassifier(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    model.train()
    losses = []
    
    print("Starting quick training...")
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
    
    return model

if __name__ == "__main__":
    print("Quick Training for Portfolio Demonstration")
    print("="*45)
    print("Classes:", CLASS_NAMES)
    print("This will train quickly with minimal data for demo purposes")
    print()
    
    trained_model = quick_train_model(epochs=3, save_path="satellite_classifier.pth")
    print("Quick training completed successfully!")
    print("You can now run the CNN-enhanced app with a trained model!")