from ultralytics import YOLOWorld

with open("classes.txt") as f:
    classes = [line.strip() for line in f if line.strip()]

model = YOLOWorld("/home/tonan/study/cpp_study/study-LLM-VLM/yolov8s-worldv2.pt")
model.set_classes(classes)
model.export(format="onnx", imgsz=640, opset=12)
