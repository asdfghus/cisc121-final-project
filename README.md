# cisc121-final-project
facial memetic

# demonstration video
[Watch the EmojiSense demonstration
](https://youtu.be/n4IMyKYWQio)
# outside resources
https://chatgpt.com/share/6b221677-15a0-83e8-8ac6-03475f51ca73
used a little bit of ai but mainly found youtube videos and searched specefic things online and used google ai overview and reddit

# EmojiSense

## Overview

EmojiSense is an interactive Python application that uses a webcam and facial expression recognition to display an emoji corresponding to the expression detected.

The project demonstrates how computer vision and a pre trained mlm's can be integrated into a graphical application. Users can start and stop detection, view their webcam feed, and see the predicted expression and confidence update in real time.

This project, EmojiSense identifies visible facial expression patterns. It cannot determine a person's actual emotions or reliably know how they feel. This can be improved through more data such as heart rate and blood pressure and a constant up to date sample of subjects blood and hormone levels as well as the brain head sticker things to refine and more accurately detect emotions.

## Features

- Live webcam preview.
- Facial expression recognition using a pre trained FER model.
- Seven expression categories: happy, sad, angry, surprise, fear, disgust, and neutral.
- Emoji corresponding to the detected expression.
- Confidence score for the prediction.
- Start and Stop Detection buttons.
- No face detection and feedback.
- Background threads for camera capture and recognition to help keep the interface responsive.

## Technologies Used

- **Python 3.12** – Main programming language.
- **Tkinter** – Graphical user interface.
- **OpenCV** – Webcam access and image processing.
- **Pillow** – Displaying camera frames in the interface.
- **FER** – Facial expression recognition.
- **TensorFlow** – Machine learning framework used by the recognition model.
- **Threading** – Running camera capture and recognition separately from the GUI.

## Installation

### 1. Install Python

Install Python 3.12.

### 2. Clone the repository

git clone "https://github.com/asdfghus/cisc121-final-project.git"
cd emojisense


### 3. Create a virtual environment

python3.12 -m venv .venv


### 4. Activate the environment

On macOS or Linux:

source .venv/bin/activate

## How to Run

Run the application from the project directory:


Allow camera access if your operating system asks for permission.

Click **Start Detection** to begin. Click **Stop Detection** to stop the webcam and recognition process.

## How It Works

1. OpenCV captures frames from the webcam.
2. The FER model analyzes camera frames and predicts a facial expression category.
3. EmojiSense associates the predicted category with an emoji using a Python dictionary.
4. Tkinter updates the displayed emoji, expression name, and confidence score.
5. Background threads handle camera capture and recognition so the GUI can remain responsive.

## Limitations

- Predictions can be inaccurate or inconsistent.
- Lighting, camera quality, and facial positioning can affect recognition.
- Facial expressions do not necessarily represent a person's actual emotions.
- The application depends on webcam access and the installed machine learning libraries.

## Lessons Learned

Through this project, I practiced using Python functions, dictionaries, lists, loops, conditions, and threading. I also learned how to access a webcam using OpenCV, display images in Tkinter, and integrate a pre trained machine learning model into an application.

One of the biggest challenges was keeping the graphical interface responsive while performing continuous facial expression recognition. Separating camera capture and recognition into background threads helped address this.
This project was heavily inspired by a previous hackathon i participated in that wasn’t fully completed, and i recreated it after seeing a similar project on instagram that put gifs in response to facial expressions and movements compared to just the emotion. I further improved it with the accuracy level which rises as the face remains the same, kind of falling in the gamblers fallacy which can be improved. 

## Future Improvements

- Improve prediction stability using a rolling window of recent predictions.
- Add more visual customization and interface options.
- Improve error handling for unavailable cameras and recognition failures.
- Allow users to customize the emoji associated with each expression.

## Demonstration Video again

[Watch the EmojiSense demonstration](https://youtu.be/n4IMyKYWQio)
