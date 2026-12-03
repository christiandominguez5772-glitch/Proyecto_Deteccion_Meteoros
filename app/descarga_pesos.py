"""
Descarga los pesos del modelo entrenado desde el Release del repo.
- models/best.pth       (PyTorch)
- app/modelo.onnx       (ONNX)

    python app/descarga_pesos.py
    
"""
import urllib.request
from pathlib import Path

# Descarga desde el release del repo
BASE = "https://github.com/christiandominguez5772-glitch/Proyecto_Deteccion_Meteoros/releases/download/v1.0/"
RAIZ = Path(__file__).resolve().parent.parent

ARCHIVOS = {
    "best.pth": RAIZ / "models" / "best.pth",
    "modelo.onnx": RAIZ / "app" / "modelo.onnx",
}

for nombre, destino in ARCHIVOS.items():
    if destino.exists():
        print(f"Ya existe: {destino}")
        continue
    print(f"Descargando {nombre}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(".part")  # Un corte no deja el archivo a medias
    try:
        urllib.request.urlretrieve(BASE + nombre, parcial)
    except Exception as e:
        parcial.unlink(missing_ok=True)
        raise SystemExit(f"No se pudo descargar {nombre}: {e}")
    parcial.replace(destino)
    print(f"Listo: {destino}")