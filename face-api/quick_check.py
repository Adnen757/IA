import os
import pandas as pd

base_path = os.path.dirname(__file__)
studentDetailsPath = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
modelPath = os.path.join(base_path, 'model', 'Trainner.yml')

print("=" * 50)
print("QUICK CHECK: DID YOU TRAIN THE MODEL?")
print("=" * 50)

# Check students
print("\n1. Current students in database:")
if os.path.exists(studentDetailsPath):
    df = pd.read_csv(studentDetailsPath)
    for _, row in df.iterrows():
        print(f"   - ID: {row['Id']}, Name: {row['Name']}")
else:
    print("   No student details found!")

# Check model
print("\n2. Model file:")
if os.path.exists(modelPath):
    import time
    mtime = os.path.getmtime(modelPath)
    print(f"   ✓ Model exists: {modelPath}")
    print(f"   ✓ Last modified: {time.ctime(mtime)}")
else:
    print("   ✗ Model NOT found!")

print("\n" + "=" * 50)
print("IMPORTANT:")
print("If you added a new student and didn't retrain,")
print("run this command NOW:")
print("   python train_simple.py")
print("=" * 50)
