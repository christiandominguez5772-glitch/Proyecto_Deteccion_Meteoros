"""
Descarga el dataset de meteoros en data/Meteors.zip.
Es una copia sin modificar del original (Zenodo, CC BY 4.0), en el Release del repo.

Uso:  python data/descarga_dataset.py
"""
import urllib.request
from pathlib import Path

# Descarga desde el release del repo
URL = "https://github.com/christiandominguez5772-glitch/Proyecto_Deteccion_Meteoros/releases/download/v1.0/Meteors.zip"

DESTINO = Path(__file__).resolve().parent / "Meteors.zip"

if DESTINO.exists():
    print(f"Ya existe: {DESTINO}")
else:
    print("Descargando (340 MB)...")
    parcial = DESTINO.with_suffix(".part")  # Un corte no deja el zip a medias
    urllib.request.urlretrieve(URL, parcial)
    parcial.replace(DESTINO)
    print(f"Listo: {DESTINO}")