from ultralytics import YOLO

modelos = [
    "runs/detect/ram_150/weights/best.pt",
    "runs/detect/ram_300/weights/best.pt"
]

for nombre in modelos:

    model = YOLO(nombre)

    metrics = model.val(data="dataRAM.yaml")

    print("Modelo:", nombre)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)