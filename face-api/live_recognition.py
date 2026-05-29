import cv2
import numpy as np
import os
import requests
import time

BASE_PATH = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_PATH, 'model', 'Trainner.yml')
CASCADE_PATH = os.path.join(BASE_PATH, 'haarcascade_frontalface_default.xml')

from services.train import TrainImages

def get_student_names():
    """Fetch student names from the Inscription table in the backend."""
    try:
        response = requests.get("http://localhost:3001/inscription")
        inscriptions = response.json().get('inscription', [])
        # Map User ID -> Fullname
        return {int(ins['user']['id']): ins['user']['fullname'] for ins in inscriptions if ins.get('user')}
    except Exception as e:
        print(f"Error fetching names: {e}")
        return {}

def main():
    print("\n" + "="*50)
    print(" [AUTO-SYNC] Synchronizing with Database...")
    print("="*50)
    
    # Automatically sync and train before starting
    sync_result = TrainImages()
    if sync_result['status'] == 'success':
        print(f"✅ {sync_result['message']}")
    else:
        print(f"⚠️ {sync_result['message']}")

    if not os.path.exists(MODEL_PATH):
        print("ERROR: Model not found even after sync. Please check database photos.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    
    # Get names from DB
    id_to_name = get_student_names()
    print(f"Loaded {len(id_to_name)} students from Database.")

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened(): cam = cv2.VideoCapture(0)

    print("Camera ready! Press 'q' to quit.")

    while True:
        ret, frame = cam.read()
        if not ret: continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            id_num, dist = recognizer.predict(gray[y:y+h, x:x+w])
            
            # Confidence in LBPH is distance (lower is better, typically < 100)
            # We treat dist < 70 as a good match for now
            if dist < 85:
                match_name = id_to_name.get(id_num, "Unknown")
            else:
                match_name = "Unknown"
                
            color = (0, 255, 0) if match_name != "Unknown" else (0, 0, 255)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{match_name} ({int(dist)})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Recognition (Database Sync)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
