import os
import time
import cv2
import pandas as pd
import numpy as np
from PIL import Image
import io


def recognize_attendance():
    try:
        modelPath = os.path.join(os.path.dirname(__file__), '..', 'model', 'Trainner.yml')
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(modelPath)
        harcascadePath = os.path.join(os.path.dirname(__file__), '..', 'haarcascade_frontalface_default.xml')
        faceCascade = cv2.CascadeClassifier(harcascadePath)
        studentDetailsPath = os.path.join(os.path.dirname(__file__), '..', 'StudentDetails', 'StudentDetails.csv')
        df = pd.read_csv(studentDetailsPath)
        
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cam.isOpened():
            cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
            if not cam.isOpened():
                return {"error": "Could not open webcam. Please check if it's connected and not used by another app."}
        
        cam.set(3, 640)
        cam.set(4, 480)
        minW = 0.1 * cam.get(3)
        minH = 0.1 * cam.get(4)
        
        recognized_student = None
        start_time = time.time()
        timeout = 30
        consecutive_detections = 0
        required_consecutive = 3
        
        while True:
            if time.time() - start_time > timeout:
                break
                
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
                
                if conf < 100 and (100 - conf) > 20:
                    aa = df.loc[df['Id'] == Id]['Name'].values
                    if len(aa) > 0:
                        consecutive_detections += 1
                        if consecutive_detections >= required_consecutive:
                            recognized_student = {
                                "student_id": int(Id),
                                "name": str(aa[0]),
                                "status": "present",
                                "confidence": round(100 - conf)
                            }
                            cam.release()
                            cv2.destroyAllWindows()
                            return recognized_student
                    else:
                        consecutive_detections = 0
                else:
                    consecutive_detections = 0
            
            cv2.imshow('Face Recognition - Press Q to quit', im)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cam.release()
        cv2.destroyAllWindows()
        
        if recognized_student:
            return recognized_student
        else:
            return {"error": "No student recognized"}
    except Exception as e:
        return {"error": f"Error: {str(e)}"}


async def recognize_from_image(file):
    try:
        modelPath = os.path.join(os.path.dirname(__file__), '..', 'model', 'Trainner.yml')
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(modelPath)
        harcascadePath = os.path.join(os.path.dirname(__file__), '..', 'haarcascade_frontalface_default.xml')
        faceCascade = cv2.CascadeClassifier(harcascadePath)
        studentDetailsPath = os.path.join(os.path.dirname(__file__), '..', 'StudentDetails', 'StudentDetails.csv')
        df = pd.read_csv(studentDetailsPath)
        
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"error": "Could not read image"}
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=4, 
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return {"error": "No face detected in image"}
        
        for (x, y, w, h) in faces:
            Id, conf = recognizer.predict(gray[y:y+h, x:x+w])
            
            if conf < 100 and (100 - conf) > 50:
                aa = df.loc[df['Id'] == Id]['Name'].values
                if len(aa) > 0:
                    return {
                        "student_id": int(Id),
                        "name": str(aa[0]),
                        "status": "present",
                        "confidence": round(100 - conf)
                    }
        
        return {"error": "No student recognized from image"}
    except Exception as e:
        return {"error": f"Error: {str(e)}"}
