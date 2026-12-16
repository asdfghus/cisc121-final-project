
import cv2
from fer.fer import FER

# Open the webcam
camera = cv2.VideoCapture(0)

# Create the expression detector
detector = FER(mtcnn=False)

print("Press S to analyze your expression.")
print("Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not capture an image.")
        break

    # Display the live camera feed
    cv2.imshow("FER Expression Test", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        # Analyze the current frame
        result = detector.top_emotion(frame)
        print("Recognition result:", result)

    elif key == ord("q"):
        break

# Release the webcam
camera.release()
cv2.destroyAllWindows()
