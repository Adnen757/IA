import cv2

print("Testing webcam...")
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Trying camera index 1...")
    cam = cv2.VideoCapture(1)
    if not cam.isOpened():
        print("ERROR: Could not open webcam!")
        exit(1)

print("Webcam opened successfully!")
print("Press 'q' to quit...")

while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    cv2.imshow('Webcam Test - Press q to quit', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print("Webcam test completed!")
