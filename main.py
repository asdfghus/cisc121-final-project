import tkinter as tk
import cv2
import time
import threading
from PIL import Image, ImageTk
from fer.fer import FER
global latest_prediction, prediction_id
global recognition_error, recent_predictions
# Match expressions to emojis
emoji_mapping = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "surprise": "😲",
    "fear": "😨",
    "disgust": "🤢",
    "neutral": "😐"
}

# Initialize the recognition model
detector = FER(mtcnn=False)

# Create the main window
root = tk.Tk()
root.title("EmojiSense")
root.geometry("800x760")
root.resizable(False, False)

# Camera and thread variables
camera = None
running = False
stop_event = threading.Event()

capture_thread = None
recognition_thread = None

# Shared information between threads
data_lock = threading.Lock()

latest_frame = None
latest_frame_id = 0

latest_prediction = None
prediction_id = 0

# Store recent predictions for smoothing
recent_predictions = []
smoothing_window = 5

camera_error = None
recognition_error = None

displayed_prediction_id = 0
photo = None
stop_message = "Detection stopped."
closing = False


# -----------------------------
# GUI ELEMENTS
# -----------------------------

title_label = tk.Label(
    root,
    text="EmojiSense",
    font=("Arial", 28, "bold")
)
title_label.pack(pady=12)

# Buttons are always visible
button_frame = tk.Frame(root)
button_frame.pack(pady=10)

start_button = tk.Button(
    button_frame,
    text="Start Detection",
    font=("Arial", 14, "bold"),
    width=18,
    command=start_detection if False else None
)
start_button.pack(side="left", padx=12)

stop_button = tk.Button(
    button_frame,
    text="Stop Detection",
    font=("Arial", 14, "bold"),
    width=18,
    state="disabled"
)
stop_button.pack(side="left", padx=12)

# Camera preview
camera_label = tk.Label(
    root,
    text="Camera is off",
    font=("Arial", 16),
    width=800,
    height=250,
    bg="black",
    fg="white"
)
camera_label.pack(pady=10)

# Expression emoji
emoji_label = tk.Label(
    root,
    text="😐",
    font=("Arial", 65)
)
emoji_label.pack()

# Expression name
expression_label = tk.Label(
    root,
    text="Expression: Waiting",
    font=("Arial", 18)
)
expression_label.pack(pady=5)

# Confidence
confidence_label = tk.Label(
    root,
    text="Confidence: --",
    font=("Arial", 14)
)
confidence_label.pack(pady=5)

# Status
status_label = tk.Label(
    root,
    text="Detection is stopped.",
    font=("Arial", 12)
)
status_label.pack(pady=8)


# -----------------------------
# CAMERA CAPTURE THREAD
# -----------------------------

def capture_frames():
    global latest_frame, latest_frame_id, camera_error

    while not stop_event.is_set():

        success, frame = camera.read()

        if not success:
            with data_lock:
                camera_error = "Could not read from webcam."
            break

        # Save the newest camera frame
        with data_lock:
            latest_frame = frame
            latest_frame_id += 1


# -----------------------------
# FACIAL RECOGNITION THREAD
# -----------------------------

def recognize_expressions():
    global latest_prediction, prediction_id
    global recognition_error

    last_processed_id = 0

    while not stop_event.is_set():

        # Get the newest available camera frame
        with data_lock:
            frame = latest_frame
            frame_id = latest_frame_id

        # Wait if there is no new frame
        if frame is None or frame_id == last_processed_id:
            stop_event.wait(0.01)
            continue

        start_time = time.monotonic()

        try:
            result = detector.top_emotion(frame)

            if result is not None and result[0] is not None:
                emotion, confidence = result

                # Add the new prediction
                recent_predictions.append((emotion, confidence))

                # Keep only the latest five predictions
                if len(recent_predictions) > smoothing_window:
                    recent_predictions.pop(0)

                # Count how often each expression appears
                emotion_counts = {}

                for past_emotion, past_confidence in recent_predictions:
                    if past_emotion not in emotion_counts:
                        emotion_counts[past_emotion] = 0

                    emotion_counts[past_emotion] += 1

                # Find the most common expression
                most_common = max(emotion_counts, key=emotion_counts.get)

                # Average confidence for that expression
                matching_confidences = [
                    past_confidence
                    for past_emotion, past_confidence in recent_predictions
                    if past_emotion == most_common
                ]

                average_confidence = sum(matching_confidences) / len(matching_confidences)

                prediction = (most_common, average_confidence)

            else:
                # Clear old predictions when no face is detected
                recent_predictions.clear()
                prediction = None
            # Save the latest prediction
            with data_lock:
                latest_prediction = prediction
                prediction_id += 1

        except Exception as error:
            with data_lock:
                recognition_error = str(error)
            break

        last_processed_id = frame_id

        # Aim for approximately 6 predictions per second
        elapsed = time.monotonic() - start_time
        wait_time = max(0, 0.15 - elapsed)

        stop_event.wait(wait_time)


# -----------------------------
# START DETECTION
# -----------------------------

def start_detection():
    global camera, running, stop_event
    global latest_frame, latest_frame_id
    global latest_prediction, prediction_id
    global camera_error, recognition_error
    global capture_thread, recognition_thread
    global displayed_prediction_id
    global recent_predictions

    if running:
        return

    # Open the webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        status_label.config(text="Could not access webcam.")
        camera.release()
        camera = None
        return

    # Reset shared information
    with data_lock:
        latest_frame = None
        latest_frame_id = 0
        latest_prediction = None
        prediction_id = 0
        camera_error = None
        recent_predictions.clear()
        recognition_error = None

    displayed_prediction_id = 0

    # Prepare the threads
    stop_event = threading.Event()
    running = True

    start_button.config(state="disabled")
    stop_button.config(state="normal")

    status_label.config(text="Detection is running.")

    # Start camera capture
    capture_thread = threading.Thread(
        target=capture_frames,
        daemon=True
    )

    # Start facial recognition
    recognition_thread = threading.Thread(
        target=recognize_expressions,
        daemon=True
    )

    capture_thread.start()
    recognition_thread.start()


# -----------------------------
# UPDATE THE GUI
# -----------------------------

def update_interface():
    global photo, displayed_prediction_id

    if running:

        # Get the latest frame and prediction
        with data_lock:
            frame = latest_frame
            prediction = latest_prediction
            current_prediction_id = prediction_id
            cam_error = camera_error
            model_error = recognition_error

        # Display the camera preview
        if frame is not None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame = cv2.resize(rgb_frame, (640, 360))

            image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(image=image)

            camera_label.config(image=photo, text="")
            camera_label.image = photo

        # Update expression only when a new prediction arrives
        if current_prediction_id != displayed_prediction_id:
            displayed_prediction_id = current_prediction_id

            if prediction is not None:
                emotion, confidence = prediction

                emoji_label.config(
                    text=emoji_mapping.get(emotion, "😐")
                )

                expression_label.config(
                    text=f"Expression: {emotion.capitalize()}"
                )

                confidence_label.config(
                    text=f"Confidence: {confidence * 100:.1f}%"
                )

            else:
                emoji_label.config(text="😐")
                expression_label.config(text="Expression: No face detected")
                confidence_label.config(text="Confidence: --")

        # Handle errors from background threads
        if cam_error is not None:
            stop_detection("Camera error: " + cam_error)

        elif model_error is not None:
            stop_detection("Recognition error: " + model_error)

    # Keep checking for updates
    root.after(15, update_interface)


# -----------------------------
# STOP DETECTION
# -----------------------------

def stop_detection(message="Detection stopped."):
    global running, stop_message

    if not running:
        return

    running = False
    stop_message = message

    # Tell both threads to finish
    stop_event.set()

    stop_button.config(state="disabled")
    status_label.config(text="Stopping detection...")

    # Wait for threads to finish before releasing the camera
    check_threads_stopped()


def check_threads_stopped():
    global camera, capture_thread, recognition_thread, photo

    capture_alive = (
        capture_thread is not None and capture_thread.is_alive()
    )

    recognition_alive = (
        recognition_thread is not None and recognition_thread.is_alive()
    )

    if capture_alive or recognition_alive:
        root.after(50, check_threads_stopped)
        return

    # Release the webcam after the capture thread finishes
    if camera is not None:
        camera.release()
        camera = None

    capture_thread = None
    recognition_thread = None

    # Clear the camera preview
    camera_label.config(image="", text="Camera is off")
    camera_label.image = None
    photo = None

    # Reset expression information
    emoji_label.config(text="😐")
    expression_label.config(text="Expression: Waiting")
    confidence_label.config(text="Confidence: --")

    status_label.config(text=stop_message)

    # Allow detection to start again
    if not closing:
        start_button.config(state="normal")
        stop_button.config(state="disabled")


# -----------------------------
# CLOSE APPLICATION
# -----------------------------

def close_window():
    global closing

    closing = True

    if running:
        stop_detection("Application closed.")
        wait_before_closing()
    else:
        root.destroy()


def wait_before_closing():
    if capture_thread is not None and capture_thread.is_alive():
        root.after(50, wait_before_closing)
        return

    if recognition_thread is not None and recognition_thread.is_alive():
        root.after(50, wait_before_closing)
        return

    if camera is not None:
        camera.release()

    root.destroy()


# Connect the buttons to their functions
start_button.config(command=start_detection)
stop_button.config(command=stop_detection)

# Handle the window close button
root.protocol("WM_DELETE_WINDOW", close_window)

# Begin checking for camera updates
update_interface()

# Run the application
root.mainloop()

