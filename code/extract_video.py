import cv2
import matplotlib.pyplot as plt


# 打开视频文件
video = cv2.VideoCapture("./datasets/Bird.v20i.yolov8/Burung Kenari.mp4")
# 读取一帧
num = 0  # 帧计数器
save_step = 10  # 每隔30帧保存一帧
while True:
    ret, frame = video.read()
    if not ret:
        break
    # 保存每隔30帧的图像
    if num % save_step == 0 and num % 30 != 0:
        cv2.imwrite(f"./datasets/Bird.v20i.yolov8/Burung_image/frame_{num}.jpg", frame)
        print(f"保存帧: {num}")
    num += 1


