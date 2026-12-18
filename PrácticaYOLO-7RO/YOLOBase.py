from ultralytics import YOLO

model = YOLO("yolo26n.pt")

FOTO = "fotosIniciales/foto.jpg"

results = model.predict(
    source=FOTO,
    save=True,
    show=False,
    conf=0.75
)

print(results)