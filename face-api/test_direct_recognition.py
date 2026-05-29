import os
import cv2
import pandas as pd
import sys

def test_recognition_direct():
    base_path = os.path.dirname(__file__)
    modelPath = os.path.join(base_path, 'model', 'Trainner.yml')
    harcascadePath = os.path.join(base_path, 'haarcascade_frontalface_default.xml')
    studentDetailsPath = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
    
    print("=" * 50)
    print("TESTING RECOGNITION DIRECTLY")
    print("=" * 50)
    
    print("\nLoading model...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(modelPath)
    
    print("Loading face detector...")
    faceCascade = cv2.CascadeClassifier(harcascadePath)
    
    print("Loading student details...")
    df = pd.read_csv(studentDetailsPath)
    print("Students in database:")
    for _, row in df.iterrows():
        print(f"  ID {row['Id']}: {row['Name']}")
    
    print("\nOpening webcam...")
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cam.isOpened():
            print("ERROR: Could not open webcam!")
            return
    
    print("\nLook at the camera! Press 'q' to quit.")
    print("Results will show on the image and here.")
    
    last_recognized = None
    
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
                    name = aa[0]
                    label = f"{name} ({confidence:.0f}%)"
                    cv2.putText(im, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    if last_recognized != name:
                        print(f"RECOGNIZED: {name} (ID: {Id}, Confidence: {confidence:.1f}%)")
                        last_recognized = name
            else:
                cv2.putText(im, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow('Face Recognition Test - Press q to quit', im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    test_recognition_direct()
