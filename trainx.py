import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
if __name__ == '__main__': 
    model = YOLO('ultralytics/cfg/models/11/yolo11n.yaml')  
    model.load('yolo11n.pt')
    
    results = model.train(data='data.yaml',
                      epochs=500 , imgsz=1280, device=0, optimizer='SGD', workers=8, batch=2, amp=False, conf=0.4)