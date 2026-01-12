# Geospatial Land Classification with Deep Learning

This application uses deep learning to classify land types from satellite imagery. It combines traditional computer vision techniques with modern CNN approaches to identify different land cover types including forests, water bodies, urban areas, agricultural land, and barren areas.

## Features

- **CNN-Powered Classification**: Uses a custom convolutional neural network trained on synthetic satellite data
- **Traditional Methods**: Uses multiple indicators including NDVI (Normalized Difference Vegetation Index), texture analysis, and color distribution
- **Ensemble Approach**: Combines deep learning and traditional computer vision methods
- **Detailed Visualization**: Provides comprehensive analysis with 6 different visualizations
- **Confidence Scoring**: Returns confidence levels for each classification
- **Feature Analysis**: Shows detailed metrics like NDVI, texture variance, and brightness

## How to Use

1. Upload a satellite image using the interface
2. Click "Classify Image (CNN Enhanced)"
3. View the classification results and detailed analysis
4. The model will show both traditional and CNN-based predictions for comparison

## Technical Details

The model was trained on synthetic satellite imagery representing 5 land types:
- Forest
- Water Body  
- Urban Area
- Agricultural Land
- Barren/Land

The application combines both traditional computer vision techniques (NDVI, texture analysis) and deep learning approaches for robust classification.

## Model Architecture

The CNN model consists of:
- 4 convolutional layers with batch normalization
- 2 fully connected layers
- ReLU activation functions
- Dropout for regularization

## About

This project demonstrates advanced skills in deep learning, computer vision, and geospatial analysis. The model was trained using synthetic satellite data generation to simulate real-world satellite imagery classification tasks.