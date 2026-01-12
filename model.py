import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
from PIL import Image

class SatelliteClassifier(nn.Module):
    """
    A CNN model for satellite image classification
    Designed to classify land types: Forest, Water, Urban, Agriculture, Barren
    """
    def __init__(self, num_classes=5):
        super(SatelliteClassifier, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Calculate the size after convolutions and pooling
        # Assuming input size is 224x224, after 4 pooling operations: 224/(2^4) = 14
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        
        x = x.view(-1, 256 * 14 * 14)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# Define class names for satellite imagery
CLASS_NAMES = ['Forest', 'Water Body', 'Urban Area', 'Agricultural Land', 'Barren/Land']

def preprocess_image(image):
    """
    Preprocess the input image to the format expected by the model
    """
    # Convert PIL image to tensor if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert numpy array to tensor
    if isinstance(image, np.ndarray):
        if len(image.shape) == 3:
            # Ensure RGB format
            if image.shape[2] == 4:  # RGBA to RGB
                image = image[:, :, :3]
            elif image.shape[2] == 1:  # Grayscale to RGB
                image = np.repeat(image, 3, axis=2)
        image = torch.FloatTensor(image).permute(2, 0, 1)  # HWC to CHW
    
    # Normalize the image (ImageNet normalization values)
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    # Resize image to 224x224 (standard size for many CNN models)
    resize = transforms.Resize((224, 224))
    image = resize(image.unsqueeze(0))  # Add batch dimension
    image = normalize(image)
    
    return image

def load_model(model_path=None):
    """
    Load the trained model
    If no path is provided, initialize a fresh model
    """
    model = SatelliteClassifier(num_classes=5)
    
    if model_path and torch.load(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            print(f"Model loaded from {model_path}")
        except:
            print("Could not load saved model, using initialized model")
    else:
        print("Using initialized model")
    
    model.eval()  # Set to evaluation mode
    return model

def predict_with_cnn(model, image):
    """
    Make a prediction using the CNN model
    Returns class probabilities and predicted class
    """
    # Preprocess the image
    processed_image = preprocess_image(image)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(processed_image)
        probabilities = F.softmax(outputs, dim=1)[0]
        predicted_class_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class_idx].item()
        
        # Get class name
        predicted_class = CLASS_NAMES[predicted_class_idx]
        
        # Convert probabilities to dictionary
        class_probs = {CLASS_NAMES[i]: prob.item() for i, prob in enumerate(probabilities)}
    
    return predicted_class, confidence, class_probs