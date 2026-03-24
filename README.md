# SatelliteEye: Precision Satellite Imagery Classification

![Satellite Classification](https://img.shields.io/badge/AI-Satellite%20Classification-blue)
![Flask](https://img.shields.io/badge/Framework-Flask-green)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-orange)

SatelliteEye is a production-ready Flask web application that uses a custom Residual Neural Network (ResNet-style) to classify satellite imagery into 10 distinct land cover categories.

## 🚀 Features

- **Premium UI**: Modern glassmorphism design with smooth animations.
- **Blueprint Architecture**: Modular and scalable Flask structure.
- **Real-time Inference**: Drag-and-drop image upload with instant AI classification.
- **High Accuracy**: Trained on the EuroSAT dataset for reliable predictions.

## 🛠️ Tech Stack

- **Backend**: Flask (Python)
- **Deep Learning**: PyTorch, Torchvision
- **Frontend**: Vanilla HTML5, CSS3 (Inter Font, FontAwesome)
- **Model Architecture**: Custom ResNet with Residual Blocks

## 📋 Categories Supported

- Annual Crop
- Forest
- Herbaceous Vegetation
- Highway
- Industrial
- Pasture
- Permanent Crop
- Residential
- River
- Sea & Lake

## 🚦 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch and Torchvision

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/zzaffyy-shaikh/satellite-detection.git
   cd satellite-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python run.py
   ```

4. Open your browser and navigate to `http://127.0.0.1:5000`

## 📂 Project Structure

```
satalite detection/
├── app/                  # Application package
│   ├── blueprints/       # Flask Blueprints
│   ├── static/           # CSS, JS, and Uploads
│   ├── templates/        # HTML templates
│   └── utils/            # Model handler and utilities
├── best_satellite_model.pth # Trained model weights
├── run.py                # App entry point
├── requirements.txt      # Dependency list
└── README.md             # Documentation
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
