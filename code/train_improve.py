from ultralytics import YOLO
import torch

device = "0" if torch.cuda.is_available() else "cpu"
# Load a pretrained YOLOv8 model
# model = YOLO('./ultralytics/cfg/models/v8/yolov8.yaml', task='detect')  # Load a custom model configuration
model = YOLO('./ultralytics/cfg/models/v8/yolov8.yaml', task='detect')  # Load a custom model configuration

# Load pretrained weights(optional)
# model.load_state_dict(torch.load('yolov8n.pt')['model'], strict=False)

# Train the model
result = model.train(
    data="./datasets/Bird.v20i.yolov8/data.yaml",
    epochs=100,               # 减少总轮次
    batch=16,
    lr0=0.01,               # 降低初始学习率（原默认0.01）
    patience=10,             # 早停等待轮次
    device=device,
    workers=0,
    project="./weights",
    name="Bird.v20i.CBAM_finetune_improve",
    exist_ok=True,
    # freeze=[0, 1, 2, 3, 4]   # 冻结前5层（根据模型结构调整）
)

