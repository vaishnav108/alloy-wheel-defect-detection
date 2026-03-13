from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/detect/train6/weights/best.pt")

# Input image
image_path = "test.jpg"

# Run prediction
results = model(image_path)

result = results[0]

# Confidence threshold
CONF_THRESHOLD = 0.5

# If no detections or confidence too low → treat as no defect
if len(result.boxes) == 0 or result.boxes.conf.max() < CONF_THRESHOLD:

    img = cv2.imread(image_path)

    cv2.putText(
        img,
        "No defect detected",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    cv2.imwrite("output.jpg", img)

    cv2.imshow("Prediction", img)

else:

    annotated = result.plot()

    cv2.imwrite("output.jpg", annotated)

    cv2.imshow("Prediction", annotated)

cv2.waitKey(0)
cv2.destroyAllWindows()