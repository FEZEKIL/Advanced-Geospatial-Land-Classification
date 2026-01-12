import os
import requests
from PIL import Image
import io
import numpy as np

def create_sample_images():
    """Create sample satellite images for testing"""
    os.makedirs('static', exist_ok=True)

    # Sample images data - create synthetic satellite-like images
    samples = {
        'example_crops.jpg': create_sample_image('green', 'Agricultural fields'),
        'example_forest.jpg': create_sample_image('darkgreen', 'Forest area'),
        'example_water.jpg': create_sample_image('blue', 'Water body'),
        'example_urban.jpg': create_sample_image('gray', 'Urban area'),
        'example_barren.jpg': create_sample_image('brown', 'Barren land')
    }

    print("Sample images created in 'static/' directory")
    return samples

def create_sample_image(color, label):
    """Create a sample image with specified color and satellite-like features"""
    # Create a 224x224 image with the specified color
    if color == 'green':
        # Agricultural fields - green with some variation
        img_array = np.random.randint(80, 120, (224, 224, 3), dtype=np.uint8)
        img_array[:,:,1] = np.random.randint(140, 180, (224, 224))  # More green
        img_array[:,:,0] = np.random.randint(60, 100, (224, 224))   # Some red
    elif color == 'darkgreen':
        # Forest - darker green
        img_array = np.random.randint(30, 70, (224, 224, 3), dtype=np.uint8)
        img_array[:,:,1] = np.random.randint(80, 120, (224, 224))
    elif color == 'blue':
        # Water - blue tones
        img_array = np.random.randint(80, 120, (224, 224, 3), dtype=np.uint8)
        img_array[:,:,2] = np.random.randint(140, 180, (224, 224))  # More blue
        img_array[:,:,1] = np.random.randint(100, 140, (224, 224))  # Some green
    elif color == 'gray':
        # Urban - gray concrete/buildings
        img_array = np.random.randint(120, 160, (224, 224, 3), dtype=np.uint8)
        # Add some contrast for buildings - create grid pattern
        for i in range(0, 224, 20):
            img_array[i:i+2, :] = np.random.randint(80, 100, (2, 224, 3))  # Horizontal lines
            img_array[:, i:i+2] = np.random.randint(80, 100, (224, 2, 3))  # Vertical lines
    elif color == 'brown':
        # Barren/desert - brown/yellow tones
        img_array = np.random.randint(140, 180, (224, 224, 3), dtype=np.uint8)
        img_array[:,:,0] = np.random.randint(160, 200, (224, 224))  # More red
        img_array[:,:,1] = np.random.randint(120, 160, (224, 224))  # Medium green

    # Add some texture and noise to make it look more like satellite imagery
    texture = np.random.randint(-15, 15, (224, 224, 3), dtype=np.int16)
    img_array = np.clip(img_array + texture, 0, 255).astype(np.uint8)

    # Add some cloud-like features (random white patches)
    cloud_mask = np.random.random((224, 224)) > 0.95
    img_array[cloud_mask] = np.random.randint(200, 255, (np.sum(cloud_mask), 3))

    img = Image.fromarray(img_array)
    img.save(f'static/example_{color}.jpg')
    print(f"Created sample {color} image: {label}")

    return img

def download_real_samples():
    """Download real sample images from public datasets"""
    try:
        # Using public domain satellite images from various sources
        # Note: These are placeholder URLs - in practice you'd use actual APIs
        sample_urls = {
            'crops': 'https://eoimages.gsfc.nasa.gov/images/imagerecords/73000/73909/world.topo.bathy.200412.3x5400x2700.jpg',
            'forest': 'https://eoimages.gsfc.nasa.gov/images/imagerecords/73000/73908/world.topo.bathy.200411.3x5400x2700.jpg',
            'water': 'https://eoimages.gsfc.nasa.gov/images/imagerecords/73000/73910/world.topo.bathy.200413.3x5400x2700.jpg',
            'urban': 'https://eoimages.gsfc.nasa.gov/images/imagerecords/73000/73911/world.topo.bathy.200414.3x5400x2700.jpg'
        }

        for name, url in sample_urls.items():
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    img = Image.open(io.BytesIO(response.content))
                    # Resize to standard size
                    img = img.resize((224, 224))
                    img.save(f'static/example_{name}.jpg')
                    print(f"Downloaded {name} image")
                else:
                    print(f"Failed to download {name} image")
            except Exception as e:
                print(f"Error downloading {name}: {e}")

    except Exception as e:
        print(f"Download failed: {e}. Creating synthetic samples instead.")
        create_sample_images()

def create_test_coordinates():
    """Create a file with coordinates for different land types"""
    coordinates = {
        'crops': [
            (36.5, -119.5, 'Central Valley, California - Agriculture'),
            (31.0, 75.0, 'Punjab, India - Agriculture'),
            (41.5, -93.6, 'Iowa, USA - Corn Belt'),
            (51.5, 0.1, 'East Anglia, UK - Agriculture')
        ],
        'forest': [
            (-3.0, -60.0, 'Amazon Rainforest, Brazil'),
            (48.0, 8.0, 'Black Forest, Germany'),
            (45.5, -122.5, 'Pacific Northwest, USA'),
            (61.0, 25.0, 'Finland Forests')
        ],
        'water': [
            (39.0, -120.0, 'Lake Tahoe, USA'),
            (27.0, -82.0, 'Florida Coast, USA'),
            (43.7, 7.3, 'French Riviera, France'),
            (-33.9, 151.2, 'Sydney Harbour, Australia')
        ],
        'urban': [
            (40.7, -74.0, 'Manhattan, New York'),
            (35.7, 139.8, 'Tokyo, Japan'),
            (51.5, -0.1, 'London, UK'),
            (48.9, 2.4, 'Paris, France')
        ],
        'barren': [
            (36.8, -119.4, 'Mojave Desert, California'),
            (25.0, 55.0, 'Dubai Desert, UAE'),
            (-23.5, 133.5, 'Australian Outback'),
            (31.5, 35.0, 'Negev Desert, Israel')
        ]
    }

    with open('test_coordinates.txt', 'w') as f:
        f.write("Test Coordinates for Satellite Image Collection\n")
        f.write("=" * 50 + "\n\n")

        for land_type, coords in coordinates.items():
            f.write(f"{land_type.upper()} AREAS:\n")
            for lat, lon, desc in coords:
                f.write(f"  {desc}: {lat}°N, {lon}°W\n")
            f.write("\n")

    print("Created test_coordinates.txt with sample locations")

if __name__ == "__main__":
    print("Creating sample satellite images for testing...")
    create_sample_images()
    create_test_coordinates()
    print("\nSample images created! You can now test the app with these images.")
    print("For real satellite imagery, use the coordinates in test_coordinates.txt")
    print("with tools like NASA Worldview, Sentinel Hub, or Google Earth.")
