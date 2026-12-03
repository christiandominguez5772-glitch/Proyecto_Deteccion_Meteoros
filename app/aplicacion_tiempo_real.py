"""
Detector de meteoros. Cámara, video o imágenes -> resultado en pantalla.

    python app/aplicacion_tiempo_real.py --camara
    python app/aplicacion_tiempo_real.py --video mi_video.mp4 (ruta del video)
    python app/aplicacion_tiempo_real.py --imagenes data/limpio/meteor (una imagen o una carpeta)

Teclas: q o Esc = salir | cualquier otra = siguiente imagen
En la ventana hay una barra "Umbral %" para cambiar el umbral mientras corre.
"""
import argparse
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

p = argparse.ArgumentParser()
p.add_argument("--pesos", default=str(Path(__file__).parent.parent / "models" / "best.pth"))
p.add_argument("--onnx", default=str(Path(__file__).parent.parent / "app" / "modelo.onnx"),
               help="modelo exportado con src/exportar_onnx.py (usa onnxruntime); pon --onnx \"\" para usar --pesos")
p.add_argument("--arquitectura", default="efficientnet_b0")
p.add_argument("--tamano", type=int, default=128)
p.add_argument("--umbral", type=float, default=0.5)
p.add_argument("--margen", type=float, default=0.15,
               help="zona de baja confianza: de (umbral - margen) a umbral se muestra POSIBLE")
fuente = p.add_mutually_exclusive_group(required=True)   # obliga a elegir una fuente
fuente.add_argument("--camara", action="store_true")
fuente.add_argument("--video")
fuente.add_argument("--imagenes")
a = p.parse_args()
if not 0 <= a.umbral <= 1:
    p.error("--umbral debe estar entre 0 y 1")

print(f"Hardware: {platform.processor() or platform.machine()} | {os.cpu_count()} núcleos | "
      f"{platform.system()} | torch {torch.__version__}")

# cargar modelo 
try:
    if a.onnx:
        import onnxruntime as ort
        sesion = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        entrada = sesion.get_inputs()[0].name
    else:
        ck = torch.load(a.pesos, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
        sd = {k.replace("backbone.", "").replace("model.", "").replace("module.", ""): v
              for k, v in sd.items() if k not in ("media", "desv")}
        if a.arquitectura == "efficientnet_b0":
            modelo = models.efficientnet_b0(weights=None)
            n_out = sd["classifier.1.weight"].shape[0]
            modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, n_out)
        else:
            modelo = models.resnet18(weights=None)
            n_out = sd["fc.weight"].shape[0]
            modelo.fc = nn.Linear(modelo.fc.in_features, n_out)
        modelo.load_state_dict(sd)
        modelo.eval()
except Exception as e:
    raise SystemExit(f"No se pudo cargar el modelo ({a.onnx or a.pesos}): {e}")
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VENTANA = "Detector de meteoros"
est = {"t": None, "fps": None}   # para calcular los FPS


def predecir(frame):
    """Devuelve P(meteoro) para un cuadro BGR."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x = cv2.resize(gris, (a.tamano, a.tamano), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = torch.from_numpy(x)[None, None].expand(1, 3, -1, -1)
    x = (x - MEDIA) / DESV
    with torch.no_grad():
        if a.onnx:
            y = torch.from_numpy(sesion.run(None, {entrada: x.numpy()})[0])
        else:
            y = modelo(x)
    y = y.flatten()
    return float(torch.sigmoid(y[0])) if y.numel() == 1 else float(torch.softmax(y, 0)[1])


def estado(prob, umbral):
    """Tres casos: meteoro, posible (confianza baja) y sin meteoro."""
    if prob >= umbral:
        return "METEORO", (0, 0, 230)
    if prob >= umbral - a.margen:
        return "POSIBLE", (0, 200, 255)
    return "SIN METEORO", (0, 180, 0)


def dibujar(frame, prob, umbral, ms):
    texto, color = estado(prob, umbral)
    out = cv2.resize(frame, (960, max(1, int(frame.shape[0] * 960 / frame.shape[1]))))
    cv2.rectangle(out, (0, 0), (out.shape[1], 80), (30, 30, 30), -1)
    cv2.putText(out, f"{texto}  P={prob:.2f}", (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    fps = f" | {est['fps']:.1f} FPS" if est["fps"] else ""
    cv2.putText(out, f"umbral={umbral:.2f} | {ms:.0f} ms{fps}", (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)
    if texto == "METEORO":
        cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), color, 8)
    return out


def mostrar(frame, espera, flujo=False):
    """Procesa y muestra un cuadro. Devuelve la tecla pulsada (-1 si se omitió el cuadro)."""
    if frame is None or frame.size == 0:
        print("Aviso: cuadro vacío o imagen ilegible, se omite.")
        return -1
    ini = time.perf_counter()
    if flujo:                                   # FPS = tiempo entre cuadros (suavizado)
        if est["t"] is not None:
            inst = 1 / max(ini - est["t"], 1e-6)
            est["fps"] = inst if est["fps"] is None else 0.9 * est["fps"] + 0.1 * inst
        est["t"] = ini
    try:
        prob = predecir(frame)
    except Exception as e:
        print(f"Aviso: no se pudo procesar el cuadro ({e}).")
        return -1
    ms = (time.perf_counter() - ini) * 1000
    umbral = cv2.getTrackbarPos("Umbral %", VENTANA) / 100
    cv2.imshow(VENTANA, dibujar(frame, prob, umbral, ms))
    return cv2.waitKey(espera) & 0xFF


cv2.namedWindow(VENTANA)
cv2.createTrackbar("Umbral %", VENTANA, int(a.umbral * 100), 100, lambda v: None)

# fuentes
if a.imagenes:
    ruta = Path(a.imagenes)
    if not ruta.exists():
        raise SystemExit(f"No existe la ruta: {ruta}")
    fotos = [ruta] if ruta.is_file() else sorted(f for f in ruta.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not fotos:
        raise SystemExit("No se encontraron imágenes .jpg o .png en esa ruta.")
    for f in fotos:
        try:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            img = None
        if mostrar(img, 2000) in (ord("q"), 27):   # 2 s por imagen, cualquier tecla pasa a la siguiente
            break
else:
    cap = cv2.VideoCapture(0 if a.camara else a.video)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara o el video.")
    while True:
        ok, frame = cap.read()
        if not ok: # fin del video o la cámara dejó de responder
            break
        if mostrar(frame, 1, flujo=True) in (ord("q"), 27):
            break
    cap.release()
cv2.destroyAllWindows()