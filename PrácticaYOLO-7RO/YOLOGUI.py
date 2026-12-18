import gradio as gr
from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/ram_150/weights/best.pt")

def detectar(img):

    if img is None:
        return None, "Sube una imagen."

    results = model.predict(
        source=img,
        conf=0.25,
        save=False,
        verbose=False
    )

    result = results[0]

    imagen = result.plot()
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    num_objetos = len(result.boxes)

    if num_objetos == 0:
        mensaje = "No se han detectado memorias RAM."
    else:
        mensaje = f"Se han detectado {num_objetos} memorias RAM."

    return imagen, mensaje

demo = gr.Interface(
    fn=detectar,
    inputs=gr.Image(type="filepath"),
    outputs=[
        gr.Image(label="Resultado"),
        gr.Textbox(label="Memorias RAM detectadas")
    ],
    title="RAMDetector",
    description="Sube una imagen para detectar memorias RAM."
)

if __name__ == "__main__":
    demo.launch()