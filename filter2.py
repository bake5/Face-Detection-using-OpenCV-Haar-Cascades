# -*- coding: utf-8 -*-
"""
Created on Wed Feb 28 13:21:27 2024

@author: novbuddy
"""

import cv2

# Load the Haar Cascade for face detection
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the cartoon image with alpha channel (ensure it's a PNG with transparency)
cartoon_img = cv2.imread('mario.png', -1)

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

        # Create a mask using the alpha channel and invert it for the background
        mask = resized_cartoon[:, :, 3]
        mask_inv = cv2.bitwise_not(mask)

        # Split the cartoon image into its color channels
        cartoon = resized_cartoon[:, :, :3]

        # Create ROI
        roi = frame[y:y+h, x:x+w]

        # Black-out the area in ROI where the cartoon face will be placed
        img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)

        # Take only the cartoon face region
        img2_fg = cv2.bitwise_and(cartoon, cartoon, mask=mask)

        # Put the cartoon face in the ROI and modify the main frame
        dst = cv2.add(img1_bg, img2_fg)
        frame[y:y+h, x:x+w] = dst

    # Display the resulting frame
    cv2.imshow('Face Replaced with Cartoon', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
