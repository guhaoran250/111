from pathlib import Path
from textwrap import wrap

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "yolov11_repo_summary_one_page.pdf"


def emit_wrapped(text_obj, text, width=66, indent=""):
    lines = wrap(
        text,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if not lines:
        text_obj.textLine("")
        return
    text_obj.textLine(lines[0])
    for line in lines[1:]:
        text_obj.textLine(f"{indent}{line}")


def main():
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    c = canvas.Canvas(str(OUTPUT), pagesize=A4)
    width, height = A4

    text = c.beginText(34, height - 34)
    text.setFont("STSong-Light", 14)
    text.textLine("yolov11 仓库单页摘要")
    text.setFont("STSong-Light", 8.5)
    text.textLine("Based only on repository evidence")
    text.textLine("")

    text.setFont("STSong-Light", 11)
    text.textLine("是什么")
    text.setFont("STSong-Light", 9)
    emit_wrapped(
        text,
        "- 这是一个脚本型原型仓库，不是打包后的单体应用。代码显示它同时覆盖两条流程：YOLO11 厨房用品目标检测，以及 RM65 机械臂配合 RealSense D435 的手眼标定。",
        indent="  ",
    )
    text.textLine("")

    text.setFont("STSong-Light", 11)
    text.textLine("适合谁")
    text.setFont("STSong-Light", 9)
    emit_wrapped(
        text,
        "- 主要面向在 Windows 上做计算机视觉或机器人集成的开发者 / 学生，尤其是要训练厨房用品检测模型，或给 RM65 机械臂做相机外参标定的人。",
        indent="  ",
    )
    text.textLine("")

    text.setFont("STSong-Light", 11)
    text.textLine("它能做什么")
    text.setFont("STSong-Light", 9)
    bullets = [
        "- 通过 Roboflow 脚本下载 Dirty Kitchen v2 数据集。",
        "- 使用 6 个类别的 YOLO11 数据集（bowl, glass, mug, plate, pot, utensil）。",
        "- 自动把 data.yaml 中的 train / val / test 改成本机绝对路径。",
        "- 从 yolo11n.pt 启动 50 轮训练，并把结果写到 runs/detect/train。",
        "- 用训练得到的 best.pt 对本地测试图做推理，输出到 runs/detect/predict。",
        "- 保存训练证据：weights、results.csv、PR/F1 曲线、混淆矩阵等。",
        "- 采集 D435 彩图和 RM65 位姿，并用 OpenCV 手眼标定求相机到夹爪变换。",
    ]
    for bullet in bullets:
        emit_wrapped(text, bullet, indent="  ")
    text.textLine("")

    text.setFont("STSong-Light", 11)
    text.textLine("如何工作")
    text.setFont("STSong-Light", 9)
    architecture = [
        "- 数据层：repo 内已有 data/train|valid|test，共 264 张图（228 train / 22 valid / 11 test），另有 images/ 与 poses.txt 供标定流程使用。",
        "- 训练流：download_tableware_dataset.py 或现成 datasets/tableware/data/ -> train_tableware_detector_legacy.py -> Ultralytics YOLO.train() -> results/runs/detect/train/weights/best.pt 与评估图表。",
        "- 推理流：predict_tableware_detector_legacy.py 读取 results/runs/detect/train/weights/best.pt 和 datasets/tableware/data/test/images/* -> YOLO 推理 -> results/runs/detect/predict。",
        "- 标定流：step1_collect_data.py 从 pyrealsense2 取彩图、从 Robotic_Arm SDK 取机械臂位姿 -> step2_calibration.py 用棋盘角点、solvePnP、calibrateHandEye 输出外参；HTML 结果文件也已存在。",
        "- 服务拆分 / 持久化数据库 / API 网关：Not found in repo.",
    ]
    for line in architecture:
        emit_wrapped(text, line, indent="  ")
    text.textLine("")

    text.setFont("STSong-Light", 11)
    text.textLine("如何运行")
    text.setFont("STSong-Light", 9)
    run_steps = [
        "- 1. 激活 .venv。requirements.txt / pyproject.toml：Not found in repo；按导入语句至少需要 ultralytics、PyYAML、OpenCV、SciPy，标定还需要 pyrealsense2 和 Robotic_Arm SDK。",
        "- 2. 训练检测模型：python scripts/yolo11/training/train_tableware_detector.py",
        "- 3. 运行检测：python scripts/yolo11/inference/predict_tableware_detector.py",
        "- 4. 手眼标定：python step1_collect_data.py，然后 python step2_calibration.py",
        "- 单一统一入口、README、部署说明：Not found in repo.",
    ]
    for step in run_steps:
        emit_wrapped(text, step, indent="   ")

    c.drawText(text)
    c.showPage()
    c.save()
    print(OUTPUT)


if __name__ == "__main__":
    main()
