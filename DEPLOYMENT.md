# Deployment Instructions

## GitHub Repository Setup

1. Initialize the repository:
```bash
git init
git add .
git commit -m "Initial commit: Geospatial Land Classification with Deep Learning"
```

2. Add your remote repository:
```bash
git remote add origin https://github.com/YOUR_USERNAME/geospatial-classification.git
git branch -M main
git push -u origin main
```

## Hugging Face Spaces Deployment

### Option 1: Direct Upload
1. Go to [huggingface.co/spaces](https://huggingface.co/spaces)
2. Click "Create new Space"
3. Select "Gradio" SDK
4. Upload all files from this repository
5. Use `app_hf.py` as your main application file
6. Add the dependencies from `requirements_hf.txt`

### Option 2: Git Clone
1. Create a new Space on Hugging Face
2. Clone your GitHub repo to the Space
3. The Space will automatically use the requirements.txt and app_hf.py

### Files Required for Hugging Face:
- `app_hf.py` - Main application file for Hugging Face Spaces
- `model.py` - CNN model definition and utilities
- `satellite_classifier.pth` - Trained model weights
- `requirements_hf.txt` - Dependencies
- `README_HF.md` - Space description

## Local Installation

```bash
pip install -r requirements.txt
python cnn_enhanced_app.py
```

## Project Structure

```
├── app_hf.py              # Hugging Face Spaces application
├── model.py              # CNN model definition
├── satellite_classifier.pth # Trained model weights
├── cnn_enhanced_app.py   # Local CNN-enhanced app
├── advanced_app.py       # Traditional methods app
├── app.py               # Basic app
├── quick_train.py       # Quick training script
├── train_model.py       # Full training script
├── run_project.py       # Interactive menu
├── requirements.txt     # Dependencies
├── requirements_hf.txt  # Hugging Face dependencies
├── README.md           # Main documentation
├── README_HF.md        # Hugging Face Space documentation
├── PORTFOLIO_GUIDE.md  # Portfolio guide
├── DEPLOYMENT.md       # This file
└── .gitignore          # Git ignore file
```

## Notes for Hugging Face Spaces

- The model file (`satellite_classifier.pth`) is approximately 100MB
- The application may take a moment to load on first launch
- GPU acceleration is not required but will improve performance
- The app will automatically load the trained model if available
- For faster loading, you can use the quick training option if needed