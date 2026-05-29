import csv
import cv2
import os
import os.path


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass
    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass
    return False


def takeImages(Id=None, name=None):
    if Id is None:
        Id = input("Enter Your Id: ")
    if name is None:
        name = input("Enter Your Name: ")

    if is_number(Id) and name.replace(" ", "").isalpha():
        base_path = os.path.dirname(__file__)
        training_path = os.path.join(base_path, 'TrainingImage')
        student_details_path = os.path.join(base_path, 'StudentDetails', 'StudentDetails.csv')
        cascade_path = os.path.join(base_path, 'haarcascade_frontalface_default.xml')
        
        # Try CAP_DSHOW first (Windows), fall back to default backend
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cam.isOpened():
            cam = cv2.VideoCapture(0)  # fallback: no backend hint
        if not cam.isOpened():
            cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cam.isOpened():
            print("ERROR: Could not open webcam!")
            return

        # Set explicit resolution so camera initializes properly
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm-up: discard frames until we get a real (non-black) image
        print("Warming up camera, please wait...")
        import time
        import numpy as np
        time.sleep(1.0)  # let the camera sensor stabilize
        for _ in range(60):
            ret, warmup_frame = cam.read()
            if ret and warmup_frame is not None:
                brightness = np.mean(warmup_frame)
                if brightness > 5:  # not a black frame
                    break
            time.sleep(0.05)
        else:
            print("WARNING: Camera may not be sending a proper image. Check if another app is using it.")

        detector = cv2.CascadeClassifier(cascade_path)
        if detector.empty():
            print(f"ERROR: Could not load cascade file from: {cascade_path}")
            cam.release()
            return

        sampleNum = 0
        frameCount = 0

        print(f"Capturing images for ID: {Id}, Name: {name}")
        print("Look straight into the camera. Press 'q' to quit early...")
        print("(Make sure your face is well-lit and centered)")

        while True:
            ret, img = cam.read()
            if not ret:
                print("WARNING: Failed to grab frame, retrying...")
                continue

            frameCount += 1
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # CLAHE improves local contrast, much better than equalizeHist
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            # Try multiple settings from most lenient to strictest
            faces = []
            for sf, mn in [(1.05, 1), (1.1, 2), (1.3, 3)]:
                result = detector.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(20, 20))
                if len(result) > 0:
                    faces = result
                    break

            faceCount = len(faces)

            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (10, 159, 255), 2)
                sampleNum = sampleNum + 1
                img_path = os.path.join(training_path, f"{name}.{Id}.{sampleNum}.jpg")
                cv2.imwrite(img_path, gray[y:y+h, x:x+w])

            # Always show status on screen
            cv2.putText(img, f"Captured: {sampleNum}/100", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(img, f"Faces detected: {faceCount}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(img, "Press Q to quit", (10, img.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow('Capturing Face - Press q to quit', img)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif sampleNum >= 100:
                print("Captured 100 images successfully!")
                break
                
        cam.release()
        cv2.destroyAllWindows()
        
        res = f"Images Saved for ID : {Id} Name : {name}"
        print(res)
        
        header = ["Id", "Name"]
        row = [Id, name]
        
        student_exists = False
        if os.path.isfile(student_details_path):
            with open(student_details_path, 'r') as csvFile:
                reader = csv.reader(csvFile)
                for r in reader:
                    if len(r) >= 2 and r[0] == Id:
                        student_exists = True
                        break
        
        if not student_exists:
            if os.path.isfile(student_details_path):
                with open(student_details_path, 'a+', newline='') as csvFile:
                    writer = csv.writer(csvFile)
                    writer.writerow(row)
            else:
                with open(student_details_path, 'a+', newline='') as csvFile:
                    writer = csv.writer(csvFile)
                    writer.writerow(header)
                    writer.writerow(row)
        else:
            print(f"Student with ID {Id} already exists in StudentDetails.csv")
    else:
        if is_number(Id):
            print("Enter Alphabetical Name")
        if name.replace(" ", "").isalpha():
            print("Enter Numeric ID")


if __name__ == "__main__":
    takeImages()
