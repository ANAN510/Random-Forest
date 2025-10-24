from ultralytics import YOLO

model = YOLO('runs/detect/train9/weights/best.pt')  
source = r'G:\ultralytics-8.3.116\ultralytics-8.3.116\VOCdevkit\val\images\a7.png' 

model.predict(source, save=True)