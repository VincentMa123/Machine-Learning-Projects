import numpy as np
from ultralytics import yolo, YOLO
import cv2
import cvzone
import math
import torch
import functools
from PokerHand import*;
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
# Force full unpickling (be sure you trust your .pt file!)
torch.load = functools.partial(torch.load, weights_only=False)

#cap = cv2.VideoCapture("../YoloWebcam/videos/ppe-1-1.mp4")

model = YOLO('../Yolo-Weights/playingCards.pt')
classNames = ['10C', '10D', '10H', '10S',
              '2C', '2D', '2H', '2S',
              '3C', '3D', '3H', '3S',
              '4C', '4D', '4H', '4S',
              '5C', '5D', '5H', '5S',
              '6C', '6D', '6H', '6S',
              '7C', '7D', '7H', '7S',
              '8C', '8D', '8H', '8S',
              '9C', '9D', '9H', '9S',
              'AC', 'AD', 'AH', 'AS',
              'JC', 'JD', 'JH', 'JS',
              'KC', 'KD', 'KH', 'KS',
              'QC', 'QD', 'QH', 'QS']
myColor = (0, 0, 255)
while True:
    success, img = cap.read()
    result = model(img, stream = True)
    hand = []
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
            if conf > 0.5:
              hand.append(currnt_class)
              cv2.rectangle(img, (x1, y1), (x2, y2), myColor, 3)
              cvzone.putTextRect(img, f'{currnt_class}', (max(0, x1), max(35, y1)), scale = 1, thickness=1, colorB=myColor, colorT=(255, 255, 255), colorR = myColor)
    hand = list(set(hand))
    print(hand)
    if len(hand) == 5:
        result = find_pokerhand(hand)
        cvzone.putTextRect(img, f'{result}', (50, 50), scale = 3, thickness=5)
    cv2.imshow('Yolo Webcam', img)
    cv2.waitKey(1)