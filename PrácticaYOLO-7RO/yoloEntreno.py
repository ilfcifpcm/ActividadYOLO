from ultralytics import YOLO

def main():

    modeloEntrenado = "yolo26n.pt"
    numEpochs = 300

    model = YOLO(modeloEntrenado)

    model.train(
        data="dataRAM.yaml",
        epochs=numEpochs,
        imgsz=640,
        batch=16,
        device=0,
        patience=0,
        seed=42,
        name=f"ram_{numEpochs}"
    )

if __name__ == "__main__":
    main()