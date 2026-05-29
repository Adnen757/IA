import cv2
import numpy as np
import os
import requests
import time
import sys
import json
from flask import Flask, Response, jsonify
from flask_cors import CORS

# Ajouter le répertoire parent pour importer camera_client
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera_client import CameraClient

app = Flask(__name__)
CORS(app)

BASE_PATH = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_PATH, 'model', 'Trainner.yml')
CASCADE_PATH = os.path.join(BASE_PATH, 'haarcascade_frontalface_default.xml')

# Variable globale pour stocker les derniers IDs détectés
last_detected_ids = []

def get_student_names():
    """Fetch student names from the Inscription table in the backend."""
    try:
        response = requests.get("http://localhost:3001/inscription")
        inscriptions = response.json().get('inscription', [])
        return {int(ins['user']['id']): ins['user']['fullname'] for ins in inscriptions if ins.get('user')}
    except Exception as e:
        print(f"Error fetching names: {e}")
        return {}

def generate_frames():
    global last_detected_ids
    
    # Entraîner automatiquement sur les images de TrainingImage avant de charger le modèle
    try:
        from train_model import TrainImages
        TrainImages()
    except Exception as e:
        print(f"[WARNING] Erreur lors de l'entrainement automatique : {e}")
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists(MODEL_PATH):
        print("ERROR: Model not found.")
        return
        
    recognizer.read(MODEL_PATH)
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    id_to_name = get_student_names()

    RASPBERRY_PI_IP = "192.168.1.23" 
    PORT = 5899
    
    camera_client = CameraClient(RASPBERRY_PI_IP, PORT)
    connected = False
    for attempt in range(5):
        print(f"[INFO] Connexion a la Raspberry Pi (Tentative {attempt + 1}/5)...")
        if camera_client.connect():
            if camera_client.start_streaming():
                connected = True
                break
        time.sleep(1.5)
        
    if not connected:
        print("[ERROR] Camera connection failed after 5 attempts")
        return

    try:
        while True:
            frame = camera_client.get_frame()
            if frame is None:
                continue
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

            current_detected = []
            for (x, y, w, h) in faces:
                id_num, dist = recognizer.predict(gray[y:y+h, x:x+w])
                
                if dist < 85:
                    match_name = id_to_name.get(id_num, "Unknown")
                    if match_name != "Unknown" and id_num not in current_detected:
                        current_detected.append(id_num)
                else:
                    match_name = "Unknown"
                    
                color = (0, 255, 0) if match_name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{match_name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            last_detected_ids = current_detected
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
    finally:
        camera_client.stop_camera()
        camera_client.disconnect()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detected_students')
def detected_students():
    return jsonify({"detected_ids": last_detected_ids})

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)
