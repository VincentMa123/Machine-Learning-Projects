import numpy as np
from ultralytics import yolo, YOLO
import cv2
import cvzone
import math
import torch
import functools

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
# Force full unpickling (be sure you trust your .pt file!)
torch.load = functools.partial(torch.load, weights_only=False)

#cap = cv2.VideoCapture("../YoloWebcam/videos/ppe-1-1.mp4")

model = YOLO('../Yolo-Weights/ppe.pt')
classNames = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']
myColor = (0, 0, 255)
while True:
    success, img = cap.read()
    result = model(img, stream = True)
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
            if currnt_class == 'Hardhat' or currnt_class == 'Mask' or currnt_class == 'Safety Vest':
                myColor = (0, 255, 0)
            elif currnt_class == 'NO-Hardhat' or currnt_class == 'NO-Mask' or currnt_class == 'NO-Safety Vest':
                myColor = (0, 0, 255)
            else:
                myColor = (255, 0, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), myColor, 3)
            cvzone.putTextRect(img, f'{currnt_class}', (max(0, x1), max(35, y1)), scale = 1, thickness=1, colorB=myColor, colorT=(255, 255, 255), colorR = myColor)

    cv2.imshow('Yolo Webcam', img)
    cv2.waitKey(1)