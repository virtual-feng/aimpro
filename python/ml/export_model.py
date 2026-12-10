from ultralytics import YOLO
import os 
import shutil
from pathlib import Path

from dotenv import load_dotenv

installation_dir=Path(__file__).resolve().parent.parent.parent
load_dotenv(dotenv_path=os.path.join(installation_dir,'.env'))
model_dir=os.getenv("ml_model_dir")
model_path=os.path.join(model_dir,"yolo26-p2-ball-player-imgsz-1280-epochs-150-ball-relabeled.pt")
print(model_path)

model = YOLO(model_path)

print(model.model.args)

# Export to CoreML format (640x640 is the standard input size)
model.export(
    format="coreml",
    imgsz=(736, 1280),   # (height, width) — matches actual training shape
    #batch=8,
    quantize=16,           # FP16, negligible accuracy loss
    nms=False,              # YOLO26 is NMS-free
    dynamic=True,
    end2end=True
)
