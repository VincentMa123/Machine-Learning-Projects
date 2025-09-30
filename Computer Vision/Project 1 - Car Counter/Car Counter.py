import numpy as np
from ultralytics import yolo, YOLO
import cv2
import cvzone
import math
import torch
import functools
from sort import *

#cap = cv2.VideoCapture(0)
#cap.set(3, 1280)
#cap.set(4, 720)
# Force full unpickling (be sure you trust your .pt file!)
torch.load = functools.partial(torch.load, weights_only=False)

cap = cv2.VideoCapture("../YoloWebcam/videos/cars.mp4")

model = YOLO('../Yolo-Weights/yolov8l.pt')
total_count = []
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

mask = cv2.imread("mask.jpg")
tracker = Sort(max_age = 20, min_hits=3, iou_threshold=0.3)
while True:
    success, img = cap.read()
    imgRegion = cv2.bitwise_and(img, mask)
    result = model(imgRegion, stream = True)
    detections = np.empty((0, 5))
    for r in result:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1
            conf = math.ceil(box.conf[0] * 100)/100
            print(conf)
            cls = int(box.cls[0])
            currnt_class = classNames[cls];
            if (currnt_class == "car" or currnt_class == "truck" or currnt_class == "bus" or currnt_class == "motorbike") and conf > 0.3:
                #cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt = 5)
                #cvzone.putTextRect(img, f'{classNames[cls]}{conf}', (max(0, x1), max(35, y1)), scale = 0.6, thickness=1, offset = 3)
                detect_array = np.array([x1,y1, x2, y2, conf])
                detections = np.vstack((detections, detect_array))

    resultTracker = tracker.update(detections)
    cv2.line(img, (400, 297), (637, 297), (0, 0, 255), thickness=5)
    for result in resultTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2, id = int(x1), int(y1), int(x2), int(y2), int(id)
        w, h = x2 - x1, y2 - y1
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt = 5, colorR = (255, 0, 0))
        cvzone.putTextRect(img, f'{id}', (max(0, x1), max(35, y1)), scale = 2, thickness=5, offset= 10)
        print(result)
        cx, cy = x1+h//2, y1+w//2
        if ((400 < cx < 637 + 20) and (297-20 < cy < 297 + 20)):
            if total_count.count(id) == 0:
                total_count.append(id)
            cv2.line(img, (400, 297), (637, 297), (0, 255, 0), thickness=5)
        cvzone.putTextRect(img, f'Count: {len(total_count)}', (50, 50), scale = 5, thickness=5, offset= 10)
    cv2.imshow('Yolo Webcam', img)
    cv2.waitKey(1)