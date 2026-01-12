import gradio as gr
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from datetime import datetime
import io
import base64

def calculate_ndvi(image):
    """Calculate NDVI (Normalized Difference Vegetation Index)"""
    if len(image.shape) == 3:
        # Convert BGR to RGB if needed
        if image.shape[2] == 3:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image
            
        # Extract red and near-infrared bands (approximated from RGB)
        # For RGB images, we can't truly get NIR, so we'll use a heuristic
        red = img_rgb[:, :, 0].astype(np.float32)
        # Use green as a proxy for NIR (not perfect but gives some vegetation indication)
        # In real applications, true NIR data would be used
        nir = img_rgb[:, :, 1].astype(np.float32)  # Using green as proxy
        
        # Calculate NDVI: (NIR - Red) / (NIR + Red)
        ndvi = (nir - red) / (nir + red + 1e-8)  # Adding small value to avoid division by zero
        return ndvi
    return np.zeros((image.shape[0], image.shape[1]))

def advanced_land_classification(image):
    """Advanced land classification with multiple indicators"""
    if image is None:
        return None, "Please upload an image", "N/A", None
    
    # Convert to numpy if PIL Image
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Ensure image is in correct format (height, width, channels)
    if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA -> RGB
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif len(image.shape) == 2:  # Grayscale -> RGB
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    height, width = image.shape[:2]
    
    # Calculate various indices
    avg_color = np.mean(image, axis=(0, 1))
    std_color = np.std(image, axis=(0, 1))
    
    # Calculate NDVI approximation
    ndvi = calculate_ndvi(image)
    mean_ndvi = np.mean(ndvi)
    
    # Calculate texture features using local binary patterns (simplified)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    texture_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Classification logic with multiple criteria
    features = {
        'avg_red': float(avg_color[0]),
        'avg_green': float(avg_color[1]), 
        'avg_blue': float(avg_color[2]),
        'mean_ndvi': float(mean_ndvi),
        'texture_var': float(texture_var),
        'color_std': float(np.mean(std_color)),
        'brightness': float(np.mean(gray))
    }
    
    # More sophisticated classification
    if features['mean_ndvi'] > 0.2 and features['avg_green'] > features['avg_red']:
        prediction = "Forest"
        confidence = min(0.95, max(0.7, 0.7 + features['mean_ndvi'] * 0.2))
        color_map = "Greens"
    elif features['avg_blue'] > max(features['avg_red'], features['avg_green']) + 30:
        prediction = "Water Body"
        confidence = min(0.92, max(0.7, features['avg_blue'] / 255.0))
        color_map = "Blues"
    elif features['avg_red'] > max(features['avg_green'], features['avg_blue']) + 20 and features['brightness'] > 150:
        prediction = "Urban Area"
        confidence = min(0.88, max(0.65, 0.6 + features['brightness'] / 300.0))
        color_map = "Reds"
    elif features['avg_green'] > features['avg_red'] and features['avg_green'] > features['avg_blue'] and features['mean_ndvi'] > 0.1:
        prediction = "Agricultural Land"
        confidence = min(0.90, max(0.7, 0.6 + features['mean_ndvi'] * 0.3))
        color_map = "YlOrBr"
    elif features['brightness'] > 200:
        prediction = "Barren/Land"
        confidence = min(0.8, max(0.6, features['brightness'] / 255.0))
        color_map = "gray"
    else:
        prediction = "Mixed/Unknown"
        confidence = 0.6
        color_map = "viridis"
    
    # Create detailed visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Satellite Image')
    axes[0, 0].axis('off')
    
    # NDVI heatmap
    im1 = axes[0, 1].imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[0, 1].set_title('NDVI Heatmap')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # Texture variance
    im2 = axes[0, 2].imshow(gray, cmap='gray')
    axes[0, 2].set_title('Texture Analysis')
    axes[0, 2].axis('off')
    
    # Color distribution
    colors = ['red', 'green', 'blue']
    for i, color in enumerate(colors):
        axes[1, 0].plot([features[f'avg_{color}']], label=f'{color.capitalize()}', color=color, marker='o', markersize=10)
    axes[1, 0].set_title('Average Color Intensity')
    axes[1, 0].set_ylabel('Intensity')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Classification results
    classes = ['Forest', 'Water Body', 'Urban Area', 'Agricultural', 'Barren', 'Mixed']
    confidences = [0.1] * 6
    pred_idx = classes.index(prediction.split('/')[0]) if '/' in prediction else classes.index(prediction)
    confidences[pred_idx] = confidence
    
    bars = axes[1, 1].barh(classes, confidences, alpha=0.7)
    bars[pred_idx].set_alpha(1.0)
    bars[pred_idx].set_color('orange')
    
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_xlabel('Confidence Score')
    axes[1, 1].set_title('Classification Confidence')
    
    # Feature analysis
    feature_names = ['NDVI', 'Texture', 'Brightness']
    feature_values = [features['mean_ndvi'], features['texture_var']/1000, features['brightness']/255]
    
    axes[1, 2].bar(feature_names, feature_values)
    axes[1, 2].set_title('Feature Analysis')
    axes[1, 2].set_ylabel('Normalized Value')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Generate detailed analysis text
    analysis_text = f"🌍 Prediction: {prediction}\n"
    analysis_text += f"📊 Confidence: {confidence:.2%}\n"
    analysis_text += f"🌱 NDVI: {features['mean_ndvi']:.3f}\n"
    analysis_text += f": Texture Variance: {features['texture_var']:.2f}\n"
    analysis_text += f"💡 Brightness: {features['brightness']:.2f}\n"
    analysis_text += f"🕐 Analysis Time: {datetime.now().strftime('%H:%M:%S')}\n"
    
    # Return analysis dict (convert numpy types to native Python types)
    analysis_dict = {
        'prediction': str(prediction),
        'confidence': float(confidence),
        'ndvi': float(features['mean_ndvi']),
        'texture_variance': float(features['texture_var']),
        'brightness': float(features['brightness']),
        'timestamp': datetime.now().isoformat()
    }
    
    return fig, analysis_text, f"Confidence: {confidence:.2%}", analysis_dict

# Create an advanced interface
with gr.Blocks(title="Advanced Geospatial Classifier") as demo:
    gr.Markdown("# 🌍 Advanced Geospatial Land Classification")
    gr.Markdown("**AI-powered satellite image analysis with NDVI and texture analysis**")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="🛰️ Upload Satellite Image", type="numpy")
            submit_btn = gr.Button("Classify Image")
            
        with gr.Column():
            plot_output = gr.Plot(label="Detailed Analysis")
            text_output = gr.Textbox(label="Classification Results", interactive=False)
            confidence_output = gr.Textbox(label="Confidence Level", interactive=False)
    
    # Hidden component for structured data
    json_output = gr.JSON(label="Analysis Data")
    
    submit_btn.click(
        fn=advanced_land_classification,
        inputs=image_input,
        outputs=[plot_output, text_output, confidence_output, json_output]
    )
    
    # Examples
    gr.Examples(
        examples=[
            ["https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"],
            ["https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg"]
        ],
        inputs=image_input,
        label="Example Images"
    )

if __name__ == "__main__":
    try:
        demo.launch(server_name="127.0.0.1", server_port=7861, share=False)
    except Exception as e:
        print(f"Local server launch failed: {e}")
        print("Attempting to launch with share=True...")
        demo.launch(server_name="127.0.0.1", server_port=7861, share=True)