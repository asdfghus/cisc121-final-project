
import tkinter as tk
import cv2
from PIL import Image, ImageTk

# Create the main window
root = tk.Tk()
root.title("EmojiSense Camera Test")

# Create a label to display the camera
camera_label = tk.Label(root)
camera_label.pack()

# Open the webcam
camera = cv2.VideoCapture(0)


def update_camera():
    # Read a frame from the camera
    success, frame = camera.read()

    if success:
        # Convert the frame from BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert the frame into a Tkinter-compatible image
        image = Image.fromarray(frame)
        photo = ImageTk.PhotoImage(image=image)

        # Display the image
        camera_label.config(image=photo)
        camera_label.image = photo

    # Schedule the next update
    root.after(15, update_camera)


def close_window():
    # Release the webcam
    camera.release()
    root.destroy()


# Start the camera updates
update_camera()

# Handle window closing
root.protocol("WM_DELETE_WINDOW", close_window)

# Keep the window running
root.mainloop()
