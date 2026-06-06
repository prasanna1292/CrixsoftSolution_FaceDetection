import cv2
import os

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

print("Current Folder:", os.getcwd())

img = cv2.imread("image.jpg")

if img is None:
    print("ERROR: image.jpg not found or cannot be read.")
    print("Make sure image.jpg is inside the same folder as face_detect.py")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.2,
    minNeighbors=12,
    minSize=(120, 120)
)

for (x, y, w, h) in faces:
    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (255, 0, 0),
        2
    )

print("Faces detected:", len(faces))

cv2.imwrite("output.jpg", img)

print("Result saved as output.jpg")
