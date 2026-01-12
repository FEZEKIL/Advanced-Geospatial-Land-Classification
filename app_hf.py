import gradio as gr
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from datetime import datetime
from model import load_model, predict_with_cnn, CLASS_NAMES
import torch

def calculate_ndvi(image):
    """Calculate NDVI (Normalized Difference Vegetation Index)"""
    if len(image.shape) == 3:
        # Convert BGR to RGB if needed
        if image.shape[2] == 3:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image
            
        # Extract red and near-infrared bands (approximated from RGB)
        # For RGB images, we use green as a proxy for NIR
        red = img_rgb[:, :, 0].astype(np.float32)
        nir = img_rgb[:, :, 1].astype(np.float32)  # Using green as proxy for NIR
        
        # Calculate NDVI: (NIR - Red) / (NIR + Red)
        ndvi = (nir - red) / (nir + red + 1e-8)  # Adding small value to avoid division by zero
        return ndvi
    return np.zeros((image.shape[0], image.shape[1]))

def enhanced_land_classification(image):
    """Enhanced land classification using both traditional methods and CNN"""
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
    
    # Classification using traditional methods
    features = {
        'avg_red': float(avg_color[0]),
        'avg_green': float(avg_color[1]), 
        'avg_blue': float(avg_color[2]),
        'mean_ndvi': float(mean_ndvi),
        'texture_var': float(texture_var),
        'color_std': float(np.mean(std_color)),
        'brightness': float(np.mean(gray))
    }
    
    # Traditional classification
    if features['mean_ndvi'] > 0.2 and features['avg_green'] > features['avg_red']:
        traditional_prediction = "Forest"
        traditional_confidence = min(0.95, max(0.7, 0.7 + features['mean_ndvi'] * 0.2))
    elif features['avg_blue'] > max(features['avg_red'], features['avg_green']) + 30:
        traditional_prediction = "Water Body"
        traditional_confidence = min(0.92, max(0.7, features['avg_blue'] / 255.0))
    elif features['avg_red'] > max(features['avg_green'], features['avg_blue']) + 20 and features['brightness'] > 150:
        traditional_prediction = "Urban Area"
        traditional_confidence = min(0.88, max(0.65, 0.6 + features['brightness'] / 300.0))
    elif features['avg_green'] > features['avg_red'] and features['avg_green'] > features['avg_blue'] and features['mean_ndvi'] > 0.1:
        traditional_prediction = "Agricultural Land"
        traditional_confidence = min(0.90, max(0.7, 0.6 + features['mean_ndvi'] * 0.3))
    elif features['brightness'] > 200:
        traditional_prediction = "Barren/Land"
        traditional_confidence = min(0.8, max(0.6, features['brightness'] / 255.0))
    else:
        traditional_prediction = "Mixed/Unknown"
        traditional_confidence = 0.6
    
    # Load and use CNN model
    cnn_model = load_model()  # Load the CNN model
    cnn_prediction, cnn_confidence, class_probabilities = predict_with_cnn(cnn_model, image)
    
    # Combine predictions (for now, we'll use the CNN prediction as the primary result)
    # In a more sophisticated implementation, we could ensemble the predictions
    final_prediction = cnn_prediction
    final_confidence = cnn_confidence
    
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
    
    # CNN Prediction Probabilities
    sorted_probs = sorted(class_probabilities.items(), key=lambda x: x[1], reverse=True)
    top_classes = [item[0] for item in sorted_probs[:5]]
    top_probs = [item[1] for item in sorted_probs[:5]]
    
    bars = axes[1, 0].barh(top_classes, top_probs, alpha=0.7)
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_xlabel('Probability')
    axes[1, 0].set_title('CNN Classification Probabilities')
    
    # Highlight the predicted class
    pred_idx = top_classes.index(final_prediction)
    bars[pred_idx].set_color('orange')
    bars[pred_idx].set_alpha(1.0)
    
    # Traditional vs CNN Comparison
    comparison_classes = ['Traditional', 'CNN']
    comparison_scores = [traditional_confidence, final_confidence]
    
    bars2 = axes[1, 1].bar(comparison_classes, comparison_scores, color=['skyblue', 'lightcoral'])
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_ylabel('Confidence Score')
    axes[1, 1].set_title('Method Comparison')
    
    # Add value labels on bars
    for bar, score in zip(bars2, comparison_scores):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.2f}', ha='center', va='bottom')
    
    # Feature analysis
    feature_names = ['NDVI', 'Texture', 'Brightness']
    feature_values = [features['mean_ndvi'], features['texture_var']/1000, features['brightness']/255]
    
    axes[1, 2].bar(feature_names, feature_values)
    axes[1, 2].set_title('Feature Analysis')
    axes[1, 2].set_ylabel('Normalized Value')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Generate detailed analysis text
    analysis_text = f"🌍 Final Prediction: {final_prediction}\n"
    analysis_text += f"📊 CNN Confidence: {final_confidence:.2%}\n"
    analysis_text += f"🔍 Traditional Prediction: {traditional_prediction}\n"
    analysis_text += f"📊 Traditional Confidence: {traditional_confidence:.2%}\n"
    analysis_text += f"🌱 NDVI: {features['mean_ndvi']:.3f}\n"
    analysis_text += f": Texture Variance: {features['texture_var']:.2f}\n"
    analysis_text += f"💡 Brightness: {features['brightness']:.2f}\n"
    analysis_text += f"🕐 Analysis Time: {datetime.now().strftime('%H:%M:%S')}\n"
    
    # Return analysis dict
    analysis_dict = {
        'final_prediction': str(final_prediction),
        'cnn_confidence': float(final_confidence),
        'traditional_prediction': str(traditional_prediction),
        'traditional_confidence': float(traditional_confidence),
        'ndvi': float(features['mean_ndvi']),
        'texture_variance': float(features['texture_var']),
        'brightness': float(features['brightness']),
        'class_probabilities': {k: float(v) for k, v in class_probabilities.items()},
        'timestamp': datetime.now().isoformat()
    }
    
    plt.close(fig)  # Close the figure to free memory
    return fig, analysis_text, f"CNN Confidence: {final_confidence:.2%}", analysis_dict

# Create the Hugging Face Space interface
with gr.Blocks(title="CNN-Enhanced Geospatial Classifier") as demo:
    gr.Markdown("# 🌍 CNN-Enhanced Geospatial Land Classification")
    gr.Markdown("**AI-powered satellite image analysis using deep learning**")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="🛰️ Upload Satellite Image", type="numpy")
            submit_btn = gr.Button("Classify Image (CNN Enhanced)")
            
        with gr.Column():
            plot_output = gr.Plot(label="Detailed Analysis")
            text_output = gr.Textbox(label="Classification Results", interactive=False)
            confidence_output = gr.Textbox(label="CNN Confidence Level", interactive=False)
    
    # Hidden component for structured data
    json_output = gr.JSON(label="Analysis Data")
    
    submit_btn.click(
        fn=enhanced_land_classification,
        inputs=image_input,
        outputs=[plot_output, text_output, confidence_output, json_output]
    )
    
    # Examples
    gr.Examples(
        examples=[
            ["https://upload.wikimedia.org/wikipedia/commons/thumb/2/2c/Satellite_view_of_Earth.jpg/800px-Satellite_view_of_Earth.jpg"],
            ["https://upload.wikimedia.org/wikipedia/commons/thumb/a/a0/FEMA_-_52795_-_Photograph_by_Robert_Cooper_taken_on_08-31-2017_during_Hurricane_Harvey_in_South_Houston_%28cropped%29.jpg/800px-FEMA_-_52795_-_Photograph_by_Robert_Cooper_taken_on_08-31-2017_during_Hurricane_Harvey_in_South_Houston_%28cropped%29.jpg"]
        ],
        inputs=image_input,
        label="Example Images"
    )

# For Hugging Face Spaces, we define the interface differently
interface = gr.Interface(
    fn=enhanced_land_classification,
    inputs=gr.Image(label="Upload Satellite Image", type="numpy"),
    outputs=[
        gr.Plot(label="Analysis Visualization"),
        gr.Textbox(label="Results"),
        gr.Textbox(label="Confidence"),
        gr.JSON(label="Detailed Data")
    ],
    title="🌍 Geospatial Land Classification with Deep Learning",
    description="Upload a satellite image to classify land types using a trained CNN model",
    examples=[
        ["https://upload.wikimedia.org/wikipedia/commons/thumb/2/2c/Satellite_view_of_Earth.jpg/800px-Satellite_view_of_Earth.jpg"]
    ]
)

# For Hugging Face Spaces, we need to launch differently
if __name__ == "__main__":
    interface.launch()