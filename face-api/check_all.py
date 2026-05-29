import os
import cv2
import pandas as pd

base_path = os.path.dirname(__file__)
trainingPath = os.path.join(base_path, 'TrainingImage')
modelPath = os.path.join(base_path, 'model', 'Trainner.yml')
studentDetailsPath = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')

print("=" * 50)
print("STEP 1: CHECKING FILES")
print("=" * 50)

print("\n1. Checking StudentDetails:")
if os.path.exists(studentDetailsPath):
    df = pd.read_csv(studentDetailsPath)
    print(df.to_string(index=False))
else:
    print("NOT FOUND")

print("\n2. Checking model file:", modelPath)
if os.path.exists(modelPath):
    print("   OK - size:", os.path.getsize(modelPath), "bytes")
else:
    print("   NOT FOUND")

print("\n3. Checking Training images:")
if os.path.exists(trainingPath):
    image_files = [f for f in os.listdir(trainingPath) if f.endswith('.jpg')]
    
    from collections import defaultdict
    student_images = defaultdict(list)
    for f in image_files:
        parts = f.split('.')
        if len(parts) >=3:
            name = parts[0]
            sid = parts[1]
            student_images[f"{name} (ID {sid})"].append(f)
    
    for student, files in student_images.items():
        print(f"   - {student}: {len(files)} images")
        print(f"     Example: {files[0]}")

print("\n" + "=" * 50)
