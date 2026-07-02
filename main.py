import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="face_recognition_models")

import cv2
import numpy as np
import face_recognition
import os

# Paths
YOLO_DIR = 'yolo'
INPUT_DIR = 'input'
OUTPUT_DIR = 'output'

# Load YOLO
net = cv2.dnn.readNetFromDarknet(
    os.path.join(YOLO_DIR, 'yolov3.cfg'),
    os.path.join(YOLO_DIR, 'yolov3.weights')
)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# Load class labels
with open(os.path.join(YOLO_DIR, 'coco.names')) as f:
    classes = [line.strip() for line in f.readlines()]

# Load images
query_img_path = os.path.join(INPUT_DIR, 'query.jpg')
group_img_path = os.path.join(INPUT_DIR, 'group11.jpg')

if not os.path.exists(query_img_path) or not os.path.exists(group_img_path):
    raise FileNotFoundError("Input images not found in the input/ directory.")

query_img = face_recognition.load_image_file(query_img_path)
group_img = cv2.imread(group_img_path)

# Encode query face
query_encodings = face_recognition.face_encodings(query_img)
if not query_encodings:
    raise Exception("No face found in query image.")
query_encoding = query_encodings[0]

# Detect people in group image using YOLO
blob = cv2.dnn.blobFromImage(group_img, 1/255.0, (416, 416), swapRB=True, crop=False)
net.setInput(blob)
layer_outputs = net.forward(output_layers)

height, width = group_img.shape[:2]
boxes = []
confidences = []

for output in layer_outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        if classes[class_id] == 'person' and confidence > 0.5:
            box = detection[0:4] * np.array([width, height, width, height])
            (centerX, centerY, w, h) = box.astype('int')
            x = int(centerX - w / 2)
            y = int(centerY - h / 2)
            boxes.append([x, y, int(w), int(h)])
            confidences.append(float(confidence))

# Non-max suppression to remove overlapping boxes
indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.3)

if len(indices) == 0:
    raise Exception("No people detected in the group photo.")

person_faces = []
person_coords = []

for i in indices.flatten():
    x, y, w, h = boxes[i]
    # Crop person region, ensure bounds are valid
    person_img = group_img[max(0, y):y+h, max(0, x):x+w]
    # Convert to RGB for face_recognition
    person_img_rgb = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(person_img_rgb)
    if face_locations:
        face_encoding = face_recognition.face_encodings(person_img_rgb, face_locations)[0]
        person_faces.append(face_encoding)
        person_coords.append((x, y, w, h))
    else:
        # If no face detected, skip this person
        continue

if not person_faces:
    raise Exception("No faces detected in the detected people regions of the group photo.")

# Match query face to group faces
matches = face_recognition.compare_faces(person_faces, query_encoding)
distances = face_recognition.face_distance(person_faces, query_encoding)
best_match_index = np.argmin(distances)

if not matches[best_match_index]:
    raise Exception("Person not found in group photo.")

sorted_indices = np.argsort([coord[0] for coord in person_coords])
position_left = np.where(sorted_indices == best_match_index)[0][0] + 1
position_right = len(person_coords) - position_left + 1

x, y, w, h = person_coords[best_match_index]
cv2.rectangle(group_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
label = f"{position_left} from left, {position_right} from right"
cv2.putText(group_img, label, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

os.makedirs(OUTPUT_DIR, exist_ok=True)
cv2.imwrite(os.path.join(OUTPUT_DIR, 'result.jpg'), group_img)

print(f"Person found: {position_left} from left, {position_right} from right.")
print("Annotated image saved to output/result.jpg")
