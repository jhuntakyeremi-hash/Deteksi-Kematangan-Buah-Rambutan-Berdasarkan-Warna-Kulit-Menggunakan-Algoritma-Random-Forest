import os
import cv2
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATASET_DIR = 'dataset'
MODEL_PATH = 'model_rf_rambutan.pkl'
# 3 Kelas: mentah (0), matang (1), bukan_rambutan (2)
CLASSES = ["mentah", "matang", "bukan_rambutan"]

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # 1. Resize & Crop ROI 60% bagian tengah
    img = cv2.resize(img, (200, 200))
    h, w, _ = img.shape
    roi = img[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    
    # 2. Ekstraksi Fitur Warna (RGB & HSV) -> 12 Fitur
    rgb_img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    hsv_img = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    rgb_mean = np.mean(rgb_img, axis=(0, 1))
    rgb_std = np.std(rgb_img, axis=(0, 1))
    hsv_mean = np.mean(hsv_img, axis=(0, 1))
    hsv_std = np.std(hsv_img, axis=(0, 1))
    
    # 3. Ekstraksi Fitur Tekstur Rambut/Bulu Kulit Rambutan -> 4 Fitur
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Ketajaman tekstur halus (rambut rambutan memiliki frekuensi tepi tinggi & rapat)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Kepadatan tepi (Edge Density) menggunakan Canny
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    
    # Gradien Sobel X dan Y (pola arah serabut rambut)
    sobelx = np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)))
    sobely = np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)))
    
    texture_features = np.array([laplacian_var, edge_density, sobelx, sobely])
    
    # Total 16 Fitur (12 Warna + 4 Tekstur)
    features = np.hstack([rgb_mean, rgb_std, hsv_mean, hsv_std, texture_features])
    return features

X = []
y = []

print("Memulai ekstraksi fitur warna & tekstur dataset...")
for idx, class_name in enumerate(CLASSES):
    folder_path = os.path.join(DATASET_DIR, class_name)
    if not os.path.exists(folder_path):
        print(f"PERINGATAN: Folder '{folder_path}' belum dibuat!")
        continue
        
    count = 0
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        feats = extract_features(file_path)
        if feats is not None:
            X.append(feats)
            y.append(idx)
            count += 1
    print(f"- Kelas '{class_name}': {count} gambar berhasil diproses.")

X = np.array(X)
y = np.array(y)

# Split data 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Latih Random Forest Classifier
model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
model.fit(X_train, y_train)

# Evaluasi
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Model (3 Kelas): {acc * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=CLASSES))

# Simpan model baru
joblib.dump(model, MODEL_PATH)
print(f"Model berhasil disimpan ke '{MODEL_PATH}'!")