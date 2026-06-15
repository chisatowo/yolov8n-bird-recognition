import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
import os
import datetime
import threading
import time


def predict(model_file, media_file, conf_threshold, iou_threshold):

    if not model_file:
        raise gr.Error("请先上传模型文件")

    if not media_file:
        raise gr.Error("请先上传图片或视频文件")

    # 加载模型
    model = YOLO(model_file)

    # 判断文件类型
    file_ext = os.path.splitext(media_file)[1].lower()

    # 图片处理分支
    if file_ext in ['.jpg', '.jpeg', '.png']:
        # 生成唯一时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

        # 构造保存路径
        save_dir = "runs/predict/app/image"
        os.makedirs(save_dir, exist_ok=True)
        original_name = os.path.basename(media_file)
        # 需要显示指定类型，否则保存失败
        new_filename = f"image_{timestamp}.jpg"
        save_path = os.path.join(save_dir, new_filename)

        # 执行预测并保存
        img = cv2.imread(media_file)
        results = model.predict(
            img,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=640,
            save=False  # 关闭自动保存
        )

        try:
            # 生成标注图像
            annotated_img = results[0].plot()

            # 调试输出
            print(f"保存路径: {os.path.abspath(save_path)}")
            print(f"图像类型: {type(annotated_img)}, 尺寸: {annotated_img.shape}")

            # 保存图像
            cv2.imwrite(save_path, annotated_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            print("文件保存成功")
        except Exception as e:
            print(f"保存失败: {str(e)}")
            raise gr.Error(f"结果保存失败: {str(e)}")

        # 处理结果
        class_names = []
        annotated_img = img.copy()
        for result in results:
            class_names.extend([model.names[int(cls)] for cls in result.boxes.cls])
            annotated_img = result.plot()

        # 转换颜色空间
        annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
        class_counts = {name: class_names.count(name) for name in set(class_names)}
        return annotated_img, None, "\n".join([f"{k}: {v}只" for k, v in class_counts.items()])

    # 视频处理分支
    elif file_ext in ['.mp4', '.avi', '.mov']:
        # 确保video目录存在
        os.makedirs("runs/predict/app/video", exist_ok=True)

        # 生成带时间戳的唯一文件名
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        output_path = os.path.join("runs/predict/app/video", f"detection_{timestamp}.mp4")

        # 初始化视频写入器
        cap = cv2.VideoCapture(media_file.name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(3))
        frame_height = int(cap.get(4))

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*'avc1'),
            fps,
            (frame_width, frame_height)
        )

        # 处理视频帧
        class_counts = {}
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=conf_threshold, iou=iou_threshold)
            for result in results:
                current_classes = [model.names[int(cls)] for cls in result.boxes.cls]
                for cls in current_classes:
                    class_counts[cls] = class_counts.get(cls, 0) + 1
                frame = result.plot()

            writer.write(frame)

        # 释放资源
        cap.release()
        writer.release()

        return None, output_path, "视频统计：" + "\n".join([f"{k}: {v}次" for k, v in class_counts.items()])

    else:
        raise gr.Error(f"不支持的文件格式: {file_ext}")


# 全局状态管理
class DetectionState:
    def __init__(self):
        self.camera_active = False
        self.cap = None
        self.model = None


state = DetectionState()


# 实时检测生成器
def camera_stream(model_path, conf, iou):
    if not state.camera_active:
        time.sleep(1)
        return None, "请先启动检测"

    state.model = YOLO(model_path)
    state.cap = cv2.VideoCapture(0)

    while state.camera_active:
        ret, frame = state.cap.read()
        if not ret:
            break

        # 执行预测
        results = state.model.predict(frame, conf=conf, iou=iou, imgsz=640)

        # 处理结果
        annotated = results[0].plot()
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # 生成统计
        classes = [state.model.names[int(c)] for c in results[0].boxes.cls]
        counts = {k: classes.count(k) for k in set(classes)}
        stats = "实时统计：\n" + "\n".join(f"{k}: {v}只" for k, v in counts.items())

        yield annotated, stats
        time.sleep(0.05)

    # 资源释放
    if state.cap and state.cap.isOpened():
        state.cap.release()
    state.model = None


# 界面控制逻辑
def start_detection(model_file, conf, iou):
    """启动检测"""
    if not model_file:
        time.sleep(1)
        raise gr.Error("请先上传模型文件")

    if not state.camera_active:
        state.camera_active = True
        return gr.update(visible=True), "检测已启动"
    return None, "检测已在运行中"


def stop_detection():
    """停止检测"""
    state.camera_active = False
    return gr.update(visible=False), "检测已停止"


# ================ 页面控制核心逻辑 ================
def show_camera_page():
    """显示实时检测页面"""
    return [
        gr.update(visible=True),  # 显示摄像头页
        gr.update(visible=False),  # 隐藏视频页
        gr.update(visible=False)  # 隐藏主界面
    ]


def show_video_page():
    """显示视频检测页面"""
    return [
        gr.update(visible=False),  # 隐藏摄像头页
        gr.update(visible=True),  # 显示视频页
        gr.update(visible=False)  # 隐藏主界面
    ]


def back_to_main():
    """返回主界面"""
    return [
        gr.update(visible=False),  # 隐藏摄像头页
        gr.update(visible=False),  # 隐藏视频页
        gr.update(visible=True)  # 显示主界面
    ]


# ================ 主应用架构 ================
with gr.Blocks(title="智能检测系统", theme=gr.themes.Soft()) as app:
    # ----------------- 主导航界面 -----------------
    with gr.Column(visible=True, elem_id="main") as main_ui:
        gr.Markdown("# 🚀 检测系统主界面")
        with gr.Row():
            cam_btn = gr.Button("进入实时检测", variant="primary")
            vid_btn = gr.Button("进入图片\视频检测", variant="primary")

    # ----------------- 实时检测页面 -----------------
    with gr.Column(visible=False, elem_id="camera_page") as camera_ui:
        # 控制参数
        with gr.Row():
            model_input = gr.File(label="模型文件(.pt)", file_types=[".pt"])

        with gr.Row():
            conf_slider = gr.Slider(0, 1, 0.5, label="置信度阈值")
            iou_slider = gr.Slider(0, 1, 0.6, label="IOU阈值")

        # 实时画面
        with gr.Row():
            camera_view = gr.Image(label="实时画面", visible=False, height=400)
            stats_display = gr.Textbox(label="检测统计", value="等待启动...", lines=17)

        # 操作按钮
        with gr.Row():
            start_btn = gr.Button("启动检测", variant="primary")
            stop_btn = gr.Button("停止检测", variant="stop")

        # 添加返回按钮
        with gr.Row():
            back_btn = gr.Button("返回主界面", variant="secondary")

        # 事件绑定
        start_btn.click(
            fn=start_detection,
            inputs=[model_input, conf_slider, iou_slider],
            outputs=[camera_view, stats_display]
        ).then(
            fn=camera_stream,
            inputs=[model_input, conf_slider, iou_slider],
            outputs=[camera_view, stats_display]
        )

        stop_btn.click(
            fn=stop_detection,
            outputs=[camera_view, stats_display]
        )

    # ----------------- 视频检测页面 -----------------
    with gr.Column(visible=False, elem_id="video_page") as video_ui:
        # 保留您原有的视频检测组件
        gr.Markdown("# 🦉 鸟类检测系统")

        with gr.Row():
            conf_slider = gr.Slider(0, 1, 0.5, label="置信度阈值")
            iou_slider = gr.Slider(0, 1, 0.6, label="IOU阈值")

        with gr.Row():
            model_input = gr.File(label="上传模型文件 (.pt)", file_types=[".pt"])
            media_input = gr.File(label="上传图片/视频", file_types=["image", "video"])

        # 输出区（仅添加高度参数优化显示效果）
        with gr.Row():
            image_output = gr.Image(label="图片检测结果", height=400)  # 原代码
            video_output = gr.Video(label="视频检测结果", height=400)  # 原代码
            text_output = gr.Textbox(label="检测统计", lines=17)  # 原代码

        submit_btn = gr.Button("开始检测")
        submit_btn.click(
            fn=predict,
            inputs=[model_input, media_input, conf_slider, iou_slider],
            outputs=[image_output, video_output, text_output]
        )

        # 添加返回按钮
        with gr.Row():
            vid_back = gr.Button("返回主界面", variant="secondary")

    # ================ 事件绑定 ================
    # 主界面导航
    cam_btn.click(fn=show_camera_page, outputs=[camera_ui, video_ui, main_ui])
    vid_btn.click(fn=show_video_page, outputs=[camera_ui, video_ui, main_ui])

    # 各页面返回按钮
    back_btn.click(fn=back_to_main, outputs=[camera_ui, video_ui, main_ui])
    vid_back.click(fn=back_to_main, outputs=[camera_ui, video_ui, main_ui])

    # ================ 保留原有功能逻辑 ================
    # 此处保持您原有的摄像头/视频检测功能代码不变
    # ...

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7863)
