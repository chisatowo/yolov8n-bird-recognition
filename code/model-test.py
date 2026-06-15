from ultralytics import YOLO

if __name__ == '__main__':
    # 模型路径
    model_path = "./weights/Bird.v20i.CBAM_finetune_improve_1/weights/best.pt"
    model = YOLO(model_path, task="detect")
    # 数据集路径
    data_path = "./test.yaml"
    # 模型参数
    model.val(data=data_path,
              imgsz=640,
              batch=16,
              workers=0,
              conf=0.5,
              iou=0.6,
              device="0",
              project="./runs/val",
              name="Bird.v20i.CBAM_finetune_improve_1.val",
              exist_ok=True,
    )
