import cv2
import urllib
import numpy as np

# Load the Haar Cascade for face detection
classifier = cv2.CascadeClassifier(r"C:/Users/biswo/OneDrive/Desktop/SPYDER/SPYDER/haarcascade_frontalface_default.xml")

# URL of the video stream
url = "http://192.0.0.4:8080/shot.jpg"

data = []
names = []  # List to store names of persons

# Function to capture images for multiple persons
def capture_images_for_person(person_name):
    global data
    while len(data) < 100:
        image_from_url = urllib.request.urlopen(url)
        frame = np.array(bytearray(image_from_url.read()), np.uint8)
        frame = cv2.imdecode(frame, -1)

        face_points = classifier.detectMultiScale(frame, 1.3, 5)

        if len(face_points) > 0:
            for x, y, w, h in face_points:
                face_frame = frame[y:y + h + 1, x:x + w + 1]
                cv2.imshow("Only face", face_frame)
                if len(data) < 100:
                    print(len(data) + 1, "/100")
                    data.append(face_frame)
                    break
        cv2.putText(frame, str(len(data)), (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255))
        cv2.imshow("frame", frame)
        if cv2.waitKey(30) == ord("q"):
            break

    # Save the images with the person's name
    for i in range(len(data)):
        cv2.imwrite("Images/" + person_name + "_" + str(i) + ".jpg", data[i])
    print("Captured images for:", person_name)

# Main loop to capture images for multiple persons
for _ in range(3):  # Change this to the number of persons you want to capture
    name = input("Enter the name of the person: ")
    capture_images_for_person(name)
    data.clear()  # Clear data for the next person

cv2.destroyAllWindows()
