import cv2
import sys

print("=" * 50)
print("DEBUGGING WEBCAM ISSUES")
print("=" * 50)

print("\n1. Checking OpenCV version:", cv2.__version__)

print("\n2. Trying to find available cameras...")
available_cameras = []
for i in range(10):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"   ✅ Camera index {i} is available!")
            available_cameras.append(i)
        cap.release()

if not available_cameras:
    print("\n❌ NO CAMERAS FOUND!")
    print("   Possible issues:")
    print("   - Camera is disconnected")
    print("   - Another app is using the camera")
    print("   - Camera permissions not granted")
    sys.exit(1)

print(f"\n3. Found {len(available_cameras)} available camera(s): {available_cameras}")

print("\n4. Testing camera", available_cameras[0])
cap = cv2.VideoCapture(available_cameras[0], cv2.CAP_DSHOW)

if not cap.isOpened():
    print("   ❌ Failed to open camera!")
    sys.exit(1)

print("   ✅ Camera opened successfully!")

print("\n5. Testing frame capture...")
for i in range(5):
    ret, frame = cap.read()
    if ret:
        print(f"   Frame {i+1}: ✅ Captured successfully! Shape: {frame.shape}")
    else:
        print(f"   Frame {i+1}: ❌ Failed to capture!")

print("\n6. Testing face cascade...")
import os
cascade_path = os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml')
print(f"   Cascade path: {cascade_path}")
if os.path.exists(cascade_path):
    print("   ✅ Cascade file exists")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if not face_cascade.empty():
        print("   ✅ Cascade loaded successfully")
    else:
        print("   ❌ Failed to load cascade")
else:
    print("   ❌ Cascade file not found!")

print("\n7. Testing model file...")
model_path = os.path.join(os.path.dirname(__file__), 'model', 'Trainner.yml')
print(f"   Model path: {model_path}")
if os.path.exists(model_path):
    print("   ✅ Model file exists")
else:
    print("   ❌ Model file not found!")

print("\n8. Testing student details...")
student_path = os.path.join(os.path.dirname(__file__), 'StudentDetails', 'StudentDetails.csv')
print(f"   Student details path: {student_path}")
if os.path.exists(student_path):
    print("   ✅ Student details file exists")
    import pandas as pd
    df = pd.read_csv(student_path)
    print(f"   Found {len(df)} students:")
    print(df)
else:
    print("   ❌ Student details file not found!")

print("\n" + "=" * 50)
print("DEBUG COMPLETED!")
print("=" * 50)

cap.release()
print("\nPress any key to exit...")
