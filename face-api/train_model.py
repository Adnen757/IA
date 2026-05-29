import os
import time
import cv2
import numpy as np
from PIL import Image


def getImagesAndLabels(path, detector):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    faces = []
    Ids = []
    for imagePath in imagePaths:
        try:
            pilImage = Image.open(imagePath).convert('L')
            imageNp = np.array(pilImage, 'uint8')
            Id = int(os.path.split(imagePath)[-1].split(".")[1])
            
            detected_faces = detector.detectMultiScale(
                imageNp,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(30, 30)
            )
            for (x, y, w, h) in detected_faces:
                faces.append(imageNp[y:y+h, x:x+w])
                Ids.append(Id)
        except Exception as e:
            print(f"Skipping {imagePath}: {e}")
    return faces, Ids


def TrainImages():
    print("=" * 50)
    print("TRAINING FACE RECOGNITION MODEL")
    print("=" * 50)
    
    base_path = os.path.dirname(__file__)
    modelPath = os.path.join(base_path, 'model', 'Trainner.yml')
    harcascadePath = os.path.join(base_path, 'haarcascade_frontalface_default.xml')
    trainingPath = os.path.join(base_path, 'TrainingImage')
    
    print(f"\n1. Loading training images from: {trainingPath}")
    
    if not os.path.exists(trainingPath):
        print(f"ERROR: Training path not found!")
        return
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(harcascadePath)
    faces, Id = getImagesAndLabels(trainingPath, detector)
    
    if len(faces) == 0:
        print("ERROR: No training images found!")
        return
        
    print(f"2. Found {len(faces)} face crops for {len(set(Id))} unique students")
    
    print("\n3. Training model...")
    start_time = time.time()
    recognizer.train(faces, np.array(Id))
    elapsed = time.time() - start_time
    
    print(f"4. Saving model to: {modelPath}")
    recognizer.save(modelPath)
    
    print("\n[SUCCESS] Training completed successfully!")
    print(f"   Time elapsed: {elapsed:.2f} seconds")
    print(f"   Model saved: {modelPath}")
    print("=" * 50)


if __name__ == "__main__":
    TrainImages()
