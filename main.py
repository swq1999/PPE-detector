import cv2
import math
from ultralytics import YOLO

# 1. Load the Model
# Replace with 'yolo11n.pt' if you want to test the standard model first
MODEL_PATH = "hardhat_yolo11.pt" 
try:
    model = YOLO(MODEL_PATH)
    print(f"Loaded model: {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# 2. Initialize Video Capture using DirectShow (bypasses Windows MSMF bugs)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# Comment these out for now so the webcam auto-negotiates its default resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Starting video stream... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame or video ended.")
        break

    # 3. Run YOLOv11 Inference
    # conf=0.5 ensures we only show detections with 50%+ confidence
    results = model.predict(frame, conf=0.5, show=False, verbose=False)

    # 4. Process the Results
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Confidence score
            conf = math.ceil((box.conf[0] * 100)) / 100

            # Class name (e.g., 'hardhat', 'no-hardhat')
            cls = int(box.cls[0])
            class_name = model.names[cls]

            # Set color based on compliance (Green for hardhat, Red for anything else/no hardhat)
            color = (0, 255, 0) if "hardhat" in class_name.lower() and "no" not in class_name.lower() else (0, 0, 255)

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f'{class_name} {conf}', (x1, max(35, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 5. Display the Output
    cv2.imshow("Construction Site Safety Monitor Prototype", frame)

    # Press 'q' to quit the application
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()