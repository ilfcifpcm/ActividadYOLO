from ultralytics import YOLO

modelos = [
    "yolo26n.pt",
    "yolo26s.pt",
    "yolo26m.pt",
    "yolo26l.pt",
    "yolo26x.pt"
]

for nombre in modelos:

    model = YOLO(nombre)

    results = model.predict(
        source="fotosIniciales",
        save=True,
        show=False,
        conf=0.75,
        name=nombre.replace(".pt", "")
    )

    print("Modelo:", nombre)

    for result in results:
        print("Imagen:", result.path)
        print("Objetos:", len(result.boxes))
        print("Tiempo:", result.speed["inference"], "ms")