from flask import render_template, request, jsonify, current_app
from . import main_bp
from app.utils.model_handler import SatelliteDetector
import os
from werkzeug.utils import secure_filename

# Initialize detector (Lazy loading or in app factory)
detector = None

def get_detector():
    global detector
    if detector is None:
        model_path = os.path.join(current_app.root_path, '..', 'best_satellite_model.pth')
        detector = SatelliteDetector(model_path=model_path)
    return detector

@main_bp.route('/')
def index():
    return render_template('index.html')

@main_bp.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        detector = get_detector()
        result, confidence = detector.predict(filepath)

        if result:
            return jsonify({
                'class': result,
                'confidence': f"{confidence:.2f}%",
                'image_url': f"/static/uploads/{filename}"
            })
        else:
            return jsonify({'error': confidence}), 500
