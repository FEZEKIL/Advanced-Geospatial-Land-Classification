import gradio as gr
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def simple_color_classification(image):
    """Simple color-based classification for demo"""
    if image is None:
        return None, "Please upload an image", "N/A"
    
    # Convert to numpy if PIL Image
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Simple color analysis
    avg_color = np.mean(image, axis=(0,1))
    
    # Classification logic
    if avg_color[1] > avg_color[0] + 20 and avg_color[1] > avg_color[2]:
        prediction = "Crops"
        confidence = 0.85
    elif avg_color[2] > avg_color[0] + 30 and avg_color[2] > avg_color[1]:
        prediction = "Water" 
        confidence = 0.92
    elif np.mean(avg_color) < 100:
        prediction = "Forest"
        confidence = 0.78
    elif np.std(avg_color) > 40:
        prediction = "Urban"
        confidence = 0.75
    else:
        prediction = "Barren"
        confidence = 0.70
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Show original image
    ax1.imshow(image)
    ax1.set_title('Uploaded Satellite Image')
    ax1.axis('off')
    
    # Show classification results
    classes = ['Crops', 'Forest', 'Water', 'Urban', 'Barren']
    confidences = [0.1] * 5
    pred_idx = classes.index(prediction)
    confidences[pred_idx] = confidence
    
    colors = ['yellow', 'green', 'blue', 'red', 'brown']
    bars = ax2.barh(classes, confidences, color=colors, alpha=0.7)
    bars[pred_idx].set_alpha(1.0)
    
    ax2.set_xlim(0, 1)
    ax2.set_xlabel('Confidence Score')
    ax2.set_title('Land Classification Results')
    
    # Add confidence values
    for i, (bar, conf) in enumerate(zip(bars, confidences)):
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, 
                f'{conf:.1%}', va='center', fontweight='bold' if i == pred_idx else 'normal')
    
    plt.tight_layout()
    
    return fig, f"🌍 Prediction: {prediction}", f"📊 Confidence: {confidence:.2%}"

# Create the absolute simplest interface possible
demo = gr.Interface(
    fn=simple_color_classification,
    inputs=gr.Image(label="🛰️ Upload Satellite Image", type="numpy"),
    outputs=[
        gr.Plot(label="Classification Results"),
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Confidence")
    ],
    title="🌍 Geospatial Land Classification",
    description="**AI-powered satellite image analysis** - Upload any satellite image to classify land types",
    examples=[
        ["https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg"],
        ["https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"]
    ],
    allow_flagging="never"
)

if __name__ == "__main__":
    try:
        # Launch on localhost for easy access
        demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
    except Exception as e:
        print(f"Local server launch failed: {e}")
        print("Attempting to launch with share=True...")
        demo.launch(server_name="127.0.0.1", server_port=7860, share=True)