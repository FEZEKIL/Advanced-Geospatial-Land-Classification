# Advanced Geospatial Land Classification with Deep Learning

This project implements an AI-powered satellite image analysis system that can classify different types of land cover from satellite imagery using both traditional computer vision techniques and modern deep learning approaches.

## Features

- **CNN-Powered Classification**: Uses a custom convolutional neural network trained on synthetic satellite data
- **Traditional Methods**: Uses multiple indicators including NDVI (Normalized Difference Vegetation Index), texture analysis, and color distribution
- **Ensemble Approach**: Combines deep learning and traditional computer vision methods
- **Detailed Visualization**: Provides comprehensive analysis with 6 different visualizations
- **Confidence Scoring**: Returns confidence levels for each classification
- **Feature Analysis**: Shows detailed metrics like NDVI, texture variance, and brightness
- **Model Training Pipeline**: Includes synthetic satellite data generation and training scripts
- **User-Friendly Interface**: Clean, modern Gradio interface with example images

## Technical Implementation

- **NDVI Calculation**: Normalized Difference Vegetation Index for vegetation detection
- **Texture Analysis**: Uses Laplacian variance to detect texture patterns
- **Multi-Feature Classification**: Combines color, texture, and spectral information
- **Comprehensive Visualization**: 2x3 grid showing original image, NDVI heatmap, texture analysis, color distribution, classification confidence, and feature analysis

## Requirements

- Python 3.7+
- Gradio
- NumPy
- OpenCV
- Matplotlib
- Pillow

## Usage

### Running the Applications

1. **CNN-Enhanced Version (Recommended)**: Run `python cnn_enhanced_app.py` and access at `http://127.0.0.1:7862`
2. **Advanced Version**: Run `python advanced_app.py` and access at `http://127.0.0.1:7861`
3. **Basic Version**: Run `python app.py` and access at `http://127.0.0.1:7860`

### Training the Model

1. **Quick Training** (Recommended for demo): Run `python quick_train.py` to quickly train the model with minimal data
2. **Full Training**: Run `python train_model.py` to train with more comprehensive synthetic satellite data
3. The trained model will be saved as `satellite_classifier.pth`
4. The CNN-enhanced app will automatically use the saved model if available

### Interactive Menu

Run `python run_project.py` for an interactive menu to access all versions and features

4. Upload a satellite image or use example images
5. Click "Classify Image" to see the analysis

## Classification Categories

- Forest: Identified by high NDVI values and green color dominance
- Water Body: Identified by blue color dominance
- Urban Area: Identified by red color dominance and high brightness
- Agricultural Land: Identified by moderate NDVI and green color
- Barren/Land: Identified by high brightness
- Mixed/Unknown: Default category for ambiguous cases

## Resume-Worthy Enhancements

1. **Advanced Computer Vision**: Implementation of NDVI and texture analysis algorithms
2. **Scientific Approach**: Multi-feature analysis combining spectral, textural, and color information
3. **Professional UI**: Modern interface with detailed visualizations
4. **Structured Data Output**: JSON-formatted analysis results for further processing
5. **Comprehensive Documentation**: Professional README with usage instructions
6. **Deep Learning Integration**: Custom CNN model for satellite imagery classification
7. **Model Training Pipeline**: Synthetic data generation and training scripts
8. **Deployment Ready**: Configured for GitHub and Hugging Face Spaces

## Technologies Used

- **Python**: Core implementation
- **Gradio**: Web interface
- **OpenCV**: Image processing
- **NumPy**: Numerical computations
- **Matplotlib**: Data visualization