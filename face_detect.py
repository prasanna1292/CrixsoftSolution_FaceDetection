import cv2
import os

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

# Show current folder
print("Current Folder:", os.getcwd())

# Load image
img = cv2.imread("image.jpg")

# Check if image loaded successfully
if img is None:
    print("ERROR: image.jpg not found or cannot be read.")
    print("Make sure image.jpg is inside the same folder as face_detect.py")
    exit()

# Convert image to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.2,
    minNeighbors=12,
    minSize=(120, 120)
)

# Draw rectangles around detected faces
for (x, y, w, h) in faces:
    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (255, 0, 0),
        2
    )

# Print number of faces found
print("Faces detected:", len(faces))

# Display result
cv2.imwrite("output.jpg", img)

print("Result saved as output.jpg")