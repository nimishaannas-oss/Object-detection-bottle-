from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO(
    r"C:\Users\Nimisha\vs\runs\detect\bottle_!\weights\best.pt"
)

print("Classes:", model.names)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not found")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # Run detection without terminal spam
    results = model.predict(frame, verbose=False)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("Bottle Detection", annotated_frame)

    # Press Q or ESC to quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()