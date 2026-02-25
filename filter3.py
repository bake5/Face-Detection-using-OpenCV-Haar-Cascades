# -*- coding: utf-8 -*-
"""
Created on Wed Feb 28 13:37:27 2024

@author: novbuddy
"""

import cv2

# Load the Haar Cascade for face detection.
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the cartoon image with alpha channel (ensure it's a PNG with transparency).
cartoon_img = cv2.imread('mario.png', -1)

# Open a connection to the webcam.
cap = cv2.VideoCapture(0)

while True:
    # Capture frame-by-frame.
    ret, frame = cap.read()

    # Convert the frame to grayscale.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame.
    faces = face_detector.detectMultiScale(gray, 1.1, 4)

    # Replace each detected face with the cartoon image.
    for (x, y, w, h) in faces:
        # Here we decide the new width and height of the cartoon image.
        # For example, let's say we want the cartoon to be 1.5 times the face width and height.
        new_width = int(1.5 * w)
        new_height = int(cartoon_img.shape[0] * (new_width / cartoon_img.shape[1]))
        # Resize the cartoon image to these new dimensions.
        resized_cartoon = cv2.resize(cartoon_img, (new_width, new_height))

        # Create a mask using the alpha channel and its inverse.
        mask = resized_cartoon[:, :, 3]
        mask_inv = cv2.bitwise_not(mask)

        # Split the cartoon image into its color channels.
        cartoon = resized_cartoon[:, :, :3]

        # Adjust the position of the top-left corner of the new bounding box.
        x1 = x - (new_width - w) // 2
        y1 = y - (new_height - h) // 2
        x2 = x1 + new_width
        y2 = y1 + new_height

        # Check for clipping (if the image goes out of the webcam frame).
        if x1 < 0:
            x1 = 0
        if y1 < 0:
            y1 = 0
        if x2 > frame.shape[1]:
            x2 = frame.shape[1]
        if y2 > frame.shape[0]:
            y2 = frame.shape[0]

        # Re-calculate the width and height of the cartoon image.
        new_width = x2 - x1
        new_height = y2 - y1
        resized_cartoon = cv2.resize(cartoon_img, (new_width, new_height))
        mask = resized_cartoon[:, :, 3]
        mask_inv = cv2.bitwise_not(mask)
        cartoon = resized_cartoon[:, :, :3]

        # Get the region of interest (ROI) on the frame.
        roi = frame[y1:y2, x1:x2]

        # Black-out the area in ROI where the cartoon face will be placed.
        img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)

        # Take only the cartoon face region.
        img2_fg = cv2.bitwise_and(cartoon, cartoon, mask=mask)

        # Put the cartoon face in the ROI and modify the main frame.
        dst = cv2.add(img1_bg, img2_fg)
        frame[y1:y2, x1:x2] = dst

    # Display the resulting frame.
    cv2.imshow('Face Replaced with Cartoon', frame)

    # Break the loop if 'q' is pressed.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows.
cap.release()
cv2.destroyAllWindows()
