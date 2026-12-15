import os
import time
import base64
import cv2
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024

MODEL_PATH = 'model_rf_rambutan.pkl'
model = joblib.load(MODEL_PATH)

# 3 Kelas: mentah (0), matang (1), bukan_rambutan (2)
CLASSES = ["mentah", "matang", "bukan_rambutan"]

# Ambang batas minimum keyakinan bahwa gambar benar-benar rambutan (70%)
CONFIDENCE_THRESHOLD = 0.70

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # 1. Resize & Crop ROI 60% bagian tengah
    img = cv2.resize(img, (200, 200))
    h, w, _ = img.shape
    roi = img[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    
    # 2. Ekstraksi Fitur Warna (RGB & HSV)
    rgb_img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    hsv_img = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    rgb_mean = np.mean(rgb_img, axis=(0, 1))
    rgb_std = np.std(rgb_img, axis=(0, 1))
    hsv_mean = np.mean(hsv_img, axis=(0, 1))
    hsv_std = np.std(hsv_img, axis=(0, 1))
    
    # 3. Ekstraksi Fitur Tekstur Rambut/Bulu Kulit Rambutan
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    sobelx = np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)))
    sobely = np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)))
    
    texture_features = np.array([laplacian_var, edge_density, sobelx, sobely])
    
    features = np.hstack([rgb_mean, rgb_std, hsv_mean, hsv_std, texture_features])
    return features, rgb_mean, hsv_mean, edge_density

@app.route('/manifest.json')
def manifest():
    return jsonify({
        "name": "Deteksi Kematangan Rambutan AI",
        "short_name": "Rambutan AI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#020617",
        "theme_color": "#e11d48",
        "orientation": "portrait",
        "icons": [
            {
                "src": "https://cdn-icons-png.flaticon.com/512/6866/6866552.png",
                "sizes": "512x512",
                "type": "image/png"
            }
        ]
    })

@app.route('/sw.js')
def service_worker():
    js = "self.addEventListener('fetch', function(event) {});"
    return Response(js, mimetype='application/javascript')

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        filepath = None
        filename = None

        camera_data = request.form.get('camera_image')
        if camera_data and camera_data.startswith('data:image'):
            try:
                header, encoded = camera_data.split(',', 1)
                img_bytes = base64.b64decode(encoded)
                filename = f"cam_{int(time.time())}.jpg"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                with open(filepath, 'wb') as f:
                    f.write(img_bytes)
            except Exception:
                return render_template('index.html', error="Gagal memproses gambar dari kamera.")

        elif 'file' in request.files and request.files['file'].filename != '':
            file = request.files['file']
            filename = secure_filename(f"{int(time.time())}_{file.filename}")
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
        else:
            return render_template('index.html', error="Silakan pilih gambar atau ambil foto terlebih dahulu.")

        extracted = extract_features(filepath)
        if extracted is None:
            return render_template('index.html', error="File gambar tidak valid atau rusak.")
        
        features, rgb_mean, hsv_mean, edge_density = extracted
        features_reshaped = features.reshape(1, -1)
        
        pred_idx = model.predict(features_reshaped)[0]
        probs = model.predict_proba(features_reshaped)[0]
        predicted_class = CLASSES[pred_idx]
        max_prob = probs[pred_idx]

        # VALIDASI OBJEK: Tolak jika terdeteksi bukan rambutan atau confidence rendah
        if predicted_class == "bukan_rambutan" or max_prob < CONFIDENCE_THRESHOLD or edge_density < 0.03:
            if os.path.exists(filepath):
                os.remove(filepath)
            return render_template(
                'index.html',
                error="Objek ditolak! Gambar yang diunggah bukan buah rambutan atau tekstur kulit rambutan tidak terdeteksi. Silakan unggah foto buah rambutan yang jelas."
            )

        # Hitung ulang proporsi probabilitas khusus antara Mentah vs Matang
        total_rambutan_prob = probs[0] + probs[1]
        prob_mentah = round((probs[0] / total_rambutan_prob) * 100, 2)
        prob_matang = round((probs[1] / total_rambutan_prob) * 100, 2)

        prob_details = [
            {'raw': 'mentah', 'label': 'Mentah', 'percentage': prob_mentah},
            {'raw': 'matang', 'label': 'Matang', 'percentage': prob_matang}
        ]
        
        if predicted_class == "matang":
            description = "Kulit buah didominasi pigmen merah dengan tekstur rambut khas rambutan. Buah siap dipanen dan dikonsumsi."
            final_conf = prob_matang
        else:
            description = "Kulit buah masih didominasi pigmen hijau dengan tekstur rambut khas rambutan. Buah belum siap dipanen."
            final_conf = prob_mentah

        result = {
            'status': predicted_class.upper(),
            'raw_class': predicted_class,
            'description': description,
            'confidence': final_conf,
            'image_url': f"static/uploads/{filename}",
            'prob_details': prob_details,
            'rgb': [round(val, 1) for val in rgb_mean],
            'hsv': [round(val, 1) for val in hsv_mean]
        }
            
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)