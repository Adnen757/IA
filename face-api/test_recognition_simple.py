import os
import cv2
import pandas as pd
import sys

def test_recognition():
    print("=" * 50)
    print("TESTING FACE RECOGNITION")
    print("=" * 50)
    
    base_path = os.path.dirname(__file__)
    modelPath = os.path.join(base_path, 'model', 'Trainner.yml')
    harcascadePath = os.path.join(base_path, 'haarcascade_frontalface_default.xml')
    studentDetailsPath = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
    testImagePath = os.path.join(base_path, 'TrainingImage', 'hamed.1.1.jpg')
    
    print("\n1. Loading model from:", modelPath)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(modelPath)
    
    print("2. Loading face detector...")
    faceCascade = cv2.CascadeClassifier(harcascadePath)
    
    print("3. Loading student details...")
    df = pd.read_csv(studentDetailsPath)
    print("   Students found:", df.to_dict('records'))
    
    print("\n4. Testing with image:", testImagePath)
    img = cv2.imread(testImagePath)
    if img is None:
        print("   ERROR: Could not read test image!")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    print("\nTrying different detection parameters...")
    
    params_list = [
        (1.1, 4, (30, 30)),
        (1.05, 3, (20, 20)),
        (1.02, 2, (10, 10)),
    ]
    
    for scale, neighbors, min_size in params_list:
        print(f"\nTrying scaleFactor={scale}, minNeighbors={neighbors}, minSize={min_size}")
        faces = faceCascade.detectMultiScale(
            gray, 
            scaleFactor=scale, 
            minNeighbors=neighbors, 
            minSize=min_size
        )
        
        print("   Faces detected:", len(faces))
        
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                Id, conf = recognizer.predict(gray[y:y+h, x:x+w])
                
                print("\n   Recognition result:")
                print("   - Predicted ID:", Id)
                print("   - Confidence:", conf)
                print("   - Match confidence:", 100 - conf, "%")
                
                if conf < 100 and (100 - conf) > 30:
                    aa = df.loc[df['Id'] == Id]['Name'].values
                    if len(aa) > 0:
                        print("   SUCCESS: Student recognized -", aa[0])
                    else:
                        print("   ERROR: No student found with ID", Id)
                else:
                    print("   ERROR: Confidence too low! Need >30%, got", 100 - conf, "%")
            break
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    test_recognition()
