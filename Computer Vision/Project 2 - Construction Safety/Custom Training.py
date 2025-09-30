from ultralytics import YOLO
import torch
import functools
torch.load = functools.partial(torch.load, weights_only=False)
import os
import cv2

from pathlib import Path


def train_with_error_handling(model, data_path, epochs, img_size, batch_size):
    # Path to the data.yaml file
    dataset_path = data_path

    try:
        model.train(data=dataset_path, epochs=epochs, imgsz=img_size, batch=batch_size)
    except Exception as e:
        print(f"An error occurred during training: {e}")
        # Optionally, retry or clean up


if __name__ == "__main__":
    model = YOLO("../Yolo-Weights/yolov8l.pt")

    # Train the model with error handling
    train_with_error_handling(model, r"C:/Users/NIGGABALLS/PycharmProjects/PythonProject/Project 2 - Construction Safety/Construction Site Safety.v27-yolov8.yolov8/data.yaml",epochs=50,img_size=640,batch_size=4)