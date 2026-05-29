import os
import cv2
import pandas as pd

def test_recognition():
    print("=" * 50)
    print("TESTING FACE RECOGNITION")
    print("=" * 50)
    
    base_path = os.path.dirname(__file__)
    modelPath = os.path.join(base_path, 'model', 'Trainner.yml')
    harcascadePath = os.path.join(base_path, 'haarcascade_frontalface_default.xml')
    studentDetailsPath = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
    testImagePath = os.path.join(base_path, 'TrainingImage', 'hamed.1.1.jpg')
    
    print(f"\n1. Loading model from: {modelPath}")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(modelPath)
    
    print("2. Loading face detector...")
    faceCascade = cv2.CascadeClassifier(harcascadePath)
    
    print("3. Loading student details...")
    df = pd.read_csv(studentDetailsPath)
    print(f"   Students found: {df.to_dict('records')}")
    
    print(f"\n4. Testing with image: {testImagePath}")
    img = cv2.imread(testImagePath)
    if img is None:
        print("   ❌ Could not read test image!")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(gray, 1.2, 5)
    
    print(f"   Faces detected: {len(faces)}")
    
    if len(faces) == 0:
        print("   ❌ No faces detected in image!")
        return
    
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (10, 159, 255), 2)
        Id, conf = recognizer.predict(gray[y:y+h, x:x+w])
        
        print(f"\n   Recognition result:")
        print(f"   - Predicted ID: {Id}")
        print(f"   - Confidence: {conf}")
        print(f"   - Match confidence: {100 - conf}%")
        
        if conf < 100 and (100 - conf) > 30:
            aa = df.loc[df['Id'] == Id]['Name'].values
            if len(aa) > 0:
                print(f"   ✅ Student recognized: {aa[0]}")
            else:
                print(f"   ❌ No student found with ID {Id} in StudentDetails.csv")
        else:
            print(f"   ❌ Confidence too low! Need >30%, got {100 - conf}%")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    test_recognition()
