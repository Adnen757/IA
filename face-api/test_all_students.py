import requests
import os
import glob

BASE_PATH = os.path.dirname(__file__)
TRAINING_PATH = os.path.join(BASE_PATH, 'TrainingImage')
API_URL = "http://127.0.0.1:8000/recognize"

def test_all_students():
    print("=" * 60)
    print("  FACE RECOGNITION TEST - ALL STUDENTS")
    print("=" * 60)

    # Collect ALL images per student, sorted by size descending
    student_images = {}
    for img_path in glob.glob(os.path.join(TRAINING_PATH, '*.jpg')):
        filename = os.path.basename(img_path)
        parts = filename.split('.')
        if len(parts) < 3:
            continue
        name = parts[0]
        size = os.path.getsize(img_path)
        if name not in student_images:
            student_images[name] = []
        student_images[name].append((img_path, size))

    # Sort each student's images by size (largest = best quality face)
    for name in student_images:
        student_images[name].sort(key=lambda x: x[1], reverse=True)

    if not student_images:
        print("ERROR: No training images found in TrainingImage folder!")
        return

    print(f"\nFound {len(student_images)} student(s) to test.\n")

    passed = 0
    failed = 0

    for student_name, images in sorted(student_images.items()):
        print(f"  Testing: {student_name}")

        result = None
        tested_count = 0
        # Try up to 5 best images until one works
        for img_path, size in images[:5]:
            tested_count += 1
            try:
                with open(img_path, 'rb') as f:
                    response = requests.post(API_URL, files={'file': f}, timeout=10)

                if response.status_code != 200:
                    continue

                data = response.json()
                if 'error' in data:
                    continue  # no face in this image, try next

                result = data
                break

            except requests.exceptions.ConnectionError:
                print("    FAILED - Cannot connect to API!")
                print("    Make sure API is running: uvicorn main:app --reload --port 8000")
                return
            except Exception:
                continue

        print(f"    Best image : {os.path.basename(images[0][0])} ({images[0][1] // 1024} KB)")

        if result is None:
            print(f"    Result     : FAILED - No usable face found in top {tested_count} images")
            print(f"    Tip        : Re-capture images for this student with better lighting")
            failed += 1
        else:
            recognized = result.get('name', '?')
            student_id = result.get('student_id', '?')
            confidence = result.get('confidence', 0)
            correct = recognized.lower() == student_name.lower()
            status = "[CORRECT]" if correct else "[WRONG]"
            print(f"    Result     : {status}")
            print(f"    Recognized : {recognized} (ID: {student_id}, Confidence: {confidence}%)")
            if correct:
                passed += 1
            else:
                failed += 1

        print()

    print("=" * 60)
    print(f"  SUMMARY: {passed} passed, {failed} failed out of {len(student_images)} students")
    print("=" * 60)


if __name__ == "__main__":
    test_all_students()
