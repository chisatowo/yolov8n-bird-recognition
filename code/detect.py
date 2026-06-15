from ultralytics import YOLO
import os
import datetime

yolo = YOLO('./yolov8n.pt', task="detect")
result = yolo.predict(
    source="./ultralytics/assets/bus.jpg",
    save=False,
)
result[0].plot()

