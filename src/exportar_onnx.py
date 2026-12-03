"""
Exporta el modelo a ONNX y mide la latencia ANTES (PyTorch) y DESPUÉS (ONNX Runtime) en CPU.

    python src/exportar_onnx.py   

Genera app/modelo.onnx y latencia.md 
"""
import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision import models

p = argparse.ArgumentParser()
p.add_argument("--pesos", default="models/best.pth")
p.add_argument("--salida", default="app/modelo.onnx")
p.add_argument("--arquitectura", default="efficientnet_b0")
p.add_argument("--tamano", type=int, default=128)
p.add_argument("--repeticiones", type=int, default=100)
a = p.parse_args()
torch.manual_seed(0)

# mismo código de carga que app/tiempo_real_simple.py 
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

# exportar 
x = torch.randn(1, 3, a.tamano, a.tamano)
try:
    torch.onnx.export(modelo, x, a.salida, input_names=["entrada"], output_names=["salida"],
                      opset_version=17, dynamo=False)
except TypeError:   # versiones viejas de torch no tienen el argumento dynamo
    torch.onnx.export(modelo, x, a.salida, input_names=["entrada"], output_names=["salida"],
                      opset_version=17)
print(f"Modelo exportado a {a.salida}")

sesion = ort.InferenceSession(a.salida, providers=["CPUExecutionProvider"])
xn = x.numpy()


def medir(fn):
    for _ in range(10):          # calentamiento
        fn()
    t = []
    for _ in range(a.repeticiones):
        ini = time.perf_counter()
        fn()
        t.append((time.perf_counter() - ini) * 1000)
    return np.mean(t), np.percentile(t, 95)


def f_torch():
    with torch.no_grad():
        modelo(x)


def f_onnx():
    sesion.run(None, {"entrada": xn})


# comprobar que ambos dan lo mismo
with torch.no_grad():
    dif = np.abs(modelo(x).numpy() - sesion.run(None, {"entrada": xn})[0]).max()
print(f"Diferencia máxima entre salidas: {dif:.2e}")

filas = []
for nombre, fn, ruta in [("PyTorch (.pt)", f_torch, a.pesos), ("ONNX Runtime (.onnx)", f_onnx, a.salida)]:
    media, p95 = medir(fn)
    filas.append(f"| {nombre} | {media:.1f} | {p95:.1f} | {1000 / media:.1f} | {os.path.getsize(ruta) / 1e6:.1f} |")

tabla = ("| Modelo | Latencia media (ms) | Latencia p95 (ms) | FPS (solo modelo) | Tamaño (MB) |\n"
         "|---|---|---|---|---|\n" + "\n".join(filas))
hw = f"Hardware: {platform.processor() or platform.machine()}, {os.cpu_count()} núcleos, CPU, " \
     f"{a.repeticiones} repeticiones, entrada 1x3x{a.tamano}x{a.tamano}"
Path("latencia.md").write_text(tabla + "\n\n" + hw + "\n", encoding="utf-8")
print(tabla + "\n" + hw)
print("Tabla guardada en latencia.md")