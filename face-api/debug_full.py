import os
import cv2
import pandas as pd
import requests

def full_debug():
    print("=" * 60)
    print("FULL DEBUG: FACE RECOGNITION SYSTEM")
    print("=" * 60)
    
    base_path = os.path.dirname(__file__)
    modelPath = os.path.join(base_path, 'model', 'Trainner.yml')
    studentDetailsPath = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
    trainingPath = os.path.join(base_path, 'TrainingImage')
    
    # Step 1: Check model file
    print("\n[1] Checking model file...")
    if os.path.exists(modelPath):
        print(f"   ✓ Model found: {modelPath}")
        print(f"   ✓ Size: {os.path.getsize(modelPath)} bytes")
    else:
        print(f"   ✗ Model NOT found at: {modelPath}")
        print("   Please train the model first!")
        return
    
    # Step 2: Check student details
    print("\n[2] Checking StudentDetails.csv...")
    if os.path.exists(studentDetailsPath):
        df = pd.read_csv(studentDetailsPath)
        print(f"   ✓ Students found:")
        for _, row in df.iterrows():
            print(f"     - ID: {row['Id']}, Name: {row['Name']}")
    else:
        print(f"   ✗ StudentDetails.csv NOT found!")
        return
    
    # Step 3: Check training images
    print("\n[3] Checking training images...")
    if os.path.exists(trainingPath):
        image_files = [f for f in os.listdir(trainingPath) if f.endswith('.jpg')]
        print(f"   ✓ Total training images: {len(image_files)}")
        
        from collections import defaultdict
        student_counts = defaultdict(int)
        for f in image_files:
            parts = f.split('.')
            if len(parts) >= 2:
                student_id = parts[1]
                student_counts[student_id] += 1
        
        print(f"   ✓ Images per student:")
        for sid, count in student_counts.items():
            print(f"     - ID {sid}: {count} images")
    else:
        print(f"   ✗ TrainingImage folder NOT found!")
        return
    
    # Step 4: Test with webcam
    print("\n[4] Testing with webcam...")
    print("   Press 'q' to quit after testing")
    
    harcascadePath = os.path.join(base_path, 'haarcascade_frontalface_default.xml')
    faceCascade = cv2.CascadeClassifier(harcascadePath)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(modelPath)
    df = pd.read_csv(studentDetailsPath)
    
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cam.isOpened():
            print("   ✗ Could not open webcam!")
            return
    
    print("   ✓ Webcam opened successfully!")
    print("   Look at the camera - detection results will show here...")
    
    while True:
        ret, im = cam.read()
        if not ret:
            continue
            
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=4, 
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        for (x, y, w, h) in faces:
            cv2.rectangle(im, (x, y), (x + w, y + h), (10, 159, 255), 2)
            Id, conf = recognizer.predict(gray[y:y+h, x:x+w])
            confidence = 100 - conf
            
            if conf < 100 and confidence > 30:
                aa = df.loc[df['Id'] == Id]['Name'].values
                if len(aa) > 0:
                    label = f"{aa[0]} ({confidence:.0f}%)"
                    cv2.putText(im, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    print(f"   ✓ Recognized: {aa[0]} (ID: {Id}, Confidence: {confidence:.1f}%)")
            else:
                cv2.putText(im, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                print(f"   ✗ Low confidence: {confidence:.1f}% (needs >30%)")
        
        cv2.imshow('Debug - Face Recognition (Press q to quit)', im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print("DEBUG COMPLETE")
    print("=" * 60)
    print("\nTips:")
    print("- If recognition is poor, try adding more training images")
    print("- Make sure you have good lighting")
    print("- Look directly at the camera")
    print("- After adding students, always retrain the model!")

if __name__ == "__main__":
    full_debug()
