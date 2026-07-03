from ultralytics import YOLO

model = YOLO(
    r"C:\Users\Nimisha\vs\runs\detect\bottle_!\weights\best.pt"
)

print(model.names)