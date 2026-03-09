import cv2
import numpy as np
import time
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# ----------------------------------
# Device Setup
# ----------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------------
# Load Object Detection Model
# ----------------------------------
print("Loading Faster R-CNN...")
model = fasterrcnn_resnet50_fpn(pretrained=True)
model.to(device)
model.eval()
print("Model Loaded Successfully!")

transform = T.Compose([T.ToTensor()])

COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car',
    'motorcycle', 'airplane', 'bus', 'train', 'truck'
]

# ----------------------------------
# Improved Lane Detection
# ----------------------------------
def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    height, width = edges.shape
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (width, height),
        (int(width*0.55), int(height*0.6)),
        (int(width*0.45), int(height*0.6))
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    cropped = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        cropped,
        2,
        np.pi/180,
        50,
        minLineLength=40,
        maxLineGap=100
    )

    left_lines = []
    right_lines = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            slope = (y2 - y1) / (x2 - x1 + 1e-6)

            if abs(slope) < 0.5:
                continue

            if slope < 0:
                left_lines.append((x1, y1, x2, y2))
            else:
                right_lines.append((x1, y1, x2, y2))

    line_image = np.zeros_like(frame)

    def average_line(lines):
        if len(lines) == 0:
            return None

        x_coords = []
        y_coords = []

        for x1, y1, x2, y2 in lines:
            x_coords += [x1, x2]
            y_coords += [y1, y2]

        poly = np.polyfit(x_coords, y_coords, 1)
        slope, intercept = poly

        y1 = height
        y2 = int(height * 0.6)

        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)

        return (x1, y1, x2, y2)

    left_lane = average_line(left_lines)
    right_lane = average_line(right_lines)

    if left_lane is not None:
        cv2.line(line_image, (left_lane[0], left_lane[1]),
                 (left_lane[2], left_lane[3]), (0, 255, 0), 8)

    if right_lane is not None:
        cv2.line(line_image, (right_lane[0], right_lane[1]),
                 (right_lane[2], right_lane[3]), (0, 255, 0), 8)

    return line_image


# ----------------------------------
# Object Detection
# ----------------------------------
def detect_objects(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = transform(rgb).to(device).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)

    return outputs[0]


def draw_boxes(frame, outputs, threshold=0.6):
    boxes = outputs['boxes']
    scores = outputs['scores']
    labels = outputs['labels']

    for i in range(len(scores)):
        if scores[i] > threshold:
            x1, y1, x2, y2 = boxes[i].int().tolist()

            label_index = labels[i].item()
            if label_index < len(COCO_CLASSES):
                label = COCO_CLASSES[label_index]
            else:
                label = "object"

            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (0, 0, 255), 2)

            cv2.putText(frame, f"{label} {scores[i]:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

    return frame


# ----------------------------------
# Video Processing
# ----------------------------------
cap = cv2.VideoCapture("data/videos/driving.mp4")

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

video_fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / video_fps) if video_fps > 0 else 30

print("Starting Autonomous Perception System...")

while cap.isOpened():
    start_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))

    # Lane Detection
    lane_lines = detect_lanes(frame)
    combined = cv2.addWeighted(frame, 0.8, lane_lines, 1, 1)

    # Object Detection
    outputs = detect_objects(combined)
    final_output = draw_boxes(combined, outputs)

    # FPS
    end_time = time.time()
    time_diff = end_time - start_time
    fps = 1 / time_diff if time_diff > 0 else 0

    cv2.putText(final_output, f"FPS: {int(fps)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Autonomous Driving Perception", final_output)

    if cv2.waitKey(delay) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()