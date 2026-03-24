import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from satellite_model import SatelliteNet # Our custom architecture

def predict_image(image_path, model_path='best_satellite_model.pth'):
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Define Classes (Match your EuroSAT folder names exactly)
    # Order matters! Usually it's alphabetical based on folder names
    class_names = [
        'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 
        'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 
        'River', 'SeaLake'
    ]

    # 3. Load the Architecture
    model = SatelliteNet(num_classes=len(class_names)).to(device)
    
    # 4. Load your Trained Weights
    if not os.path.exists(model_path):
        print(f"❌ Error: {model_path} not found. Did you finish training?")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 5. Image Transformation (Must match training exactly)
    stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])

    # 6. Run Inference
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device) # Add batch dimension

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        result = class_names[predicted.item()]
        conf_score = confidence.item() * 100

        print("-" * 30)
        print(f"📷 Image: {os.path.basename(image_path)}")
        print(f"🛰️  Prediction: {result}")
        print(f"🎯 Confidence: {conf_score:.2f}%")
        print("-" * 30)

    except Exception as e:
        print(f"❌ Error processing image: {e}")

if __name__ == "__main__":
    # Test on one image from your val/test set
    test_img = r"C:\Users\ossam\Documents\Upwork Projects\satalite detection\testing image\images.jpg"
    predict_image(test_img)