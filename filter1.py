# -*- coding: utf-8 -*-
"""
Created on Wed Feb 28 13:10:20 2024

@author: novbuddy
"""

import cv2

# Load the Haar Cascade for face detection
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the cartoon image (ensure it's in the same directory as your script)
cartoon_img = cv2.imread('mario.png')

# Open a connection to the webcam
cap = cv2.VideoCapture(0)

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_detector.detectMultiScale(gray, 1.1, 4)

    # Replace each detected face with the cartoon image
    for (x, y, w, h) in faces:
        # Resize the cartoon image to fit the detected face
        resized_cartoon = cv2.resize(cartoon_img, (w, h))

        # Replace the face with the cartoon image
        frame[y:y+h, x:x+w] = resized_cartoon

    # Display the resulting frame
    cv2.imshow('Face Replaced with Cartoon', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
