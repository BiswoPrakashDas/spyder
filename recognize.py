"""
recognize.py - Real-time face recognition using IP Webcam
Requirements:
- final_model.h5 (trained Keras model)
- label_encoder.pickle (from consolidated_data.py)
- haarcascade_frontalface_default.xml (OpenCV Haar Cascade)
"""

import cv2
import numpy as np
import pickle
import urllib.request
from keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# Configuration
IP_WEBCAM_URL = "http://192.0.0.4:8080/shot.jpg"  # Replace with your IP Webcam URL
MIN_CONFIDENCE = 0.7  # Recognition confidence threshold
TARGET_SIZE = (100, 100)  # Model input size

def initialize_components():
    """Load model, cascade classifier and label encoder"""
    print("[STATUS] Loading components...")
    model = load_model('final_model.h5')
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    
    with open('data/label_encoder.pickle', 'rb') as f:
        le = pickle.load(f)
        
    return model, face_cascade, le

def preprocess_face(face_img):
    """Prepare face image for model prediction"""
    face_img = cv2.equalizeHist(face_img)
    face_img = cv2.resize(face_img, TARGET_SIZE)
    face_img = face_img.reshape(1, *TARGET_SIZE, 1) / 255.0  # Normalize
    return face_img

def draw_results(frame, x, y, w, h, name, confidence):
    """Draw bounding box and label on frame"""
    color = (0, 255, 0) if confidence > MIN_CONFIDENCE else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    cv2.putText(frame, 
               f"{name} ({confidence:.2f})", 
               (x, y-10), 
               cv2.FONT_HERSHEY_SIMPLEX, 
               0.8, 
               color, 
               2)

def run_recognition():
    """Main recognition loop"""
    model, face_cascade, le = initialize_components()
    
    print("[STATUS] Starting video stream...")
    while True:
        try:
            # Get frame from IP Webcam
            img_resp = urllib.request.urlopen(IP_WEBCAM_URL)
            img_arr = np.array(bytearray(img_resp.read()), dtype=np.uint8)
            frame = cv2.imdecode(img_arr, -1)
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                processed = preprocess_face(face_roi)
                pred = model.predict(processed)[0]
                predicted_id = np.argmax(pred)
                confidence = pred[predicted_id]
                name = le.inverse_transform([predicted_id])[0]
                
                if confidence > MIN_CONFIDENCE:
                    draw_results(frame, x, y, w, h, name, confidence)
            
            cv2.imshow("IP Webcam Face Recognition", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        except Exception as e:
            print(f"[ERROR] {str(e)}")
            break
    
    cv2.destroyAllWindows()
    print("[STATUS] Stream stopped")

if __name__ == "__main__":
    run_recognition()
