import requests # To call your NestJS API
import os
import cv2
import numpy as np
from PIL import Image

def TrainImages():
    print("Fetching student data from backend (http://localhost:3001/inscription)...")
    try:
        # 1. Get inscriptions from your NestJS API
        response = requests.get("http://localhost:3001/inscription")
        data = response.json()
        inscriptions = data.get('inscription', [])
    except Exception as e:
        return {"status": "error", "message": f"Could not connect to backend: {e}"}

    if not inscriptions:
        return {"status": "error", "message": "No inscriptions found in database"}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    
    # Path to the haarcascade file
    harcascadePath = os.path.join(os.path.dirname(__file__), '..', 'haarcascade_frontalface_default.xml')
    detector = cv2.CascadeClassifier(harcascadePath)
    
    # Path to the backend's stockage folder (relative to this file)
    # ai/face-api/services/train.py -> ../../../backend/stockage
    stockagePath = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'backend', 'stockage'))
    
    print(f"Reading images from: {stockagePath}")
    
    faces = []
    Ids = []

    for ins in inscriptions:
        user = ins.get('user')
        if not user: 
            print(f" [SKIP] No user object found for inscription {ins.get('id')}")
            continue
        
        user_id = user.get('id')
        fullname = user.get('fullname')
        photos = ins.get('photos', [])
        
        if not photos:
            print(f" [SKIP] Student {fullname} has no photos in database.")
            continue
            
        print(f"-> Processing Student: {fullname} (ID: {user_id})")
        
        student_samples = 0
        for photo_name in photos:
            imagePath = os.path.join(stockagePath, photo_name)
            if not os.path.exists(imagePath):
                print(f"   [!] File NOT FOUND in stockage: {photo_name}")
                continue
                
            try:
                pilImage = Image.open(imagePath).convert('L')
                imageNp = np.array(pilImage, 'uint8')
                
                # Detect face in the stored photo
                detected_faces = detector.detectMultiScale(imageNp, 1.1, 5)
                
                if len(detected_faces) == 0:
                    # Fallback: if no face detected by cascade, use the whole image (might be lower accuracy)
                    faces.append(imageNp)
                    Ids.append(int(user_id))
                    student_samples += 1
                else:
                    for (x, y, w, h) in detected_faces:
                        faces.append(imageNp[y:y+h, x:x+w])
                        Ids.append(int(user_id))
                        student_samples += 1
            except Exception as e:
                print(f"   [ERROR] Processing {photo_name}: {e}")
        
        print(f"   => Added {student_samples} samples for {fullname}")

    if not faces:
        return {"status": "error", "message": "No valid face images could be processed"}

    print(f"Training on {len(faces)} face samples...")
    recognizer.train(faces, np.array(Ids))
    
    modelPath = os.path.join(os.path.dirname(__file__), '..', 'model', 'Trainner.yml')
    os.makedirs(os.path.dirname(modelPath), exist_ok=True)
    recognizer.save(modelPath)
    
    return {"status": "success", "message": f"Trained {len(inscriptions)} students with {len(faces)} samples"}
