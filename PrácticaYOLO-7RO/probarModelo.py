from ultralytics import YOLO

model = YOLO("runs/detect/ram_300/weights/best.pt")

results = model.predict(
    source="test/images",
    save=True,
    show=False,
    conf=0.25
)

print(results)