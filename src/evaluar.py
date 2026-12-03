"""
Evalúa el modelo final con el conjunto de prueba (test).
Reproduce la misma partición del entrenamiento (mismos porcentajes y misma semilla).

    python src/evaluar.py

Genera en docs/: metricas.md, matriz_confusion.png, predicciones.csv, errores.csv y errores_test/ (imágenes mal clasificadas).
"""
import argparse
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms

p = argparse.ArgumentParser()
p.add_argument("--pesos", default="models/best.pth")
p.add_argument("--datos", default="data/limpio", help="carpeta con una subcarpeta por clase")
p.add_argument("--clase_meteoro", default="meteor", help="nombre de la carpeta de meteoros")
p.add_argument("--semilla", type=int, default=42, help="debe ser la misma que en el entrenamiento")
p.add_argument("--salida", default="docs")
a = p.parse_args()

UMBRAL = 0.5
N_BOOTSTRAP = 1000

salida = Path(a.salida)
salida.mkdir(parents=True, exist_ok=True)


# métricas de la clase meteoro (se usa en el test y en cada remuestreo)
def metricas(y_true, y_pred, probs):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "F1 macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall meteoro": tp / (tp + fn) if (tp + fn) > 0 else np.nan,
        "Precisión meteoro": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "Tasa FP": fp / (fp + tn) if (fp + tn) > 0 else np.nan,
        "ROC-AUC": roc_auc_score(y_true, probs),
        "PR-AUC": average_precision_score(y_true, probs),
    }


# la partición igual que en el entrenamiento
base_dataset = datasets.ImageFolder(root=a.datos, transform=None)
clases = base_dataset.classes
print("class_to_idx:", base_dataset.class_to_idx)
if len(clases) != 2 or a.clase_meteoro not in clases:
    raise SystemExit(f"Se esperaban 2 clases y una llamada '{a.clase_meteoro}'. Encontré: {clases}. "
                     "Usa --clase_meteoro con el nombre exacto de la carpeta.")
idx_meteoro = clases.index(a.clase_meteoro)
otra = clases[1 - idx_meteoro]

n_total = len(base_dataset)
n_train = int(0.7 * n_total)
n_val = int(0.15 * n_total)
n_test = n_total - n_train - n_val

_, _, test_sub = random_split(
    base_dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(a.semilla)
)
print(f"Partición: train={n_train} val={n_val} test={n_test} (deben coincidir con Experimentos)")

# transformación en validación
val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# mismas imágenes y mismo orden, ahora con la transformación
dataset_tf = datasets.ImageFolder(root=a.datos, transform=val_transform)
test_idx = list(test_sub.indices)
rutas_test = [dataset_tf.samples[i][0] for i in test_idx]
loader = DataLoader(Subset(dataset_tf, test_idx), batch_size=64, shuffle=False, num_workers=0)

# mismo modelo que en Experimentos
modelo = models.efficientnet_b0(weights=None)
modelo.classifier[0] = nn.Dropout(p=0.5)
modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, 2)
modelo.load_state_dict(torch.load(a.pesos, map_location="cpu", weights_only=True))
modelo.eval()

# probabilidad de meteoro en el test
probs, reales = [], []
with torch.no_grad():
    for inputs, labels in loader:
        outputs = modelo(inputs)
        probs.append(torch.softmax(outputs, 1)[:, idx_meteoro].numpy())
        reales.append((labels == idx_meteoro).numpy().astype(int)) # 1 = meteoro, 0 = la otra clase
probs, y_true = np.concatenate(probs), np.concatenate(reales)

# métricas con el umbral elegido
nombres = [otra, a.clase_meteoro]
y_pred = (probs >= UMBRAL).astype(int)
puntual = metricas(y_true, y_pred, probs)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
reporte = classification_report(y_true, y_pred, labels=[0, 1], target_names=nombres, digits=3, zero_division=0)

# intervalos de confianza por bootstrap (se remuestrea el test con reemplazo)
print(f"Calculando intervalos de confianza ({N_BOOTSTRAP} remuestreos)...")
rng = np.random.default_rng(a.semilla)
remuestreos = []
for _ in range(N_BOOTSTRAP):
    idx = rng.integers(0, len(y_true), len(y_true))
    remuestreos.append(metricas(y_true[idx], y_pred[idx], probs[idx]))

filas_ic = []
for nombre, valor in puntual.items():
    valores = [r[nombre] for r in remuestreos]
    bajo, alto = np.nanpercentile(valores, [2.5, 97.5])
    filas_ic.append(f"| {nombre} | {valor:.3f} | {bajo:.3f} a {alto:.3f} |")
tabla_ic = ("| Métrica | Valor en test | IC 95% |\n"
            "|---|---|---|\n" + "\n".join(filas_ic))

# tabla de umbrales (muestra si el modelo "ve meteoros de más")
filas = []
for u in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pr = (probs >= u).astype(int)
    tp = int(((pr == 1) & (y_true == 1)).sum())
    fp = int(((pr == 1) & (y_true == 0)).sum())
    fn = int(((pr == 0) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = f1_score(y_true, pr, average="macro", zero_division=0)
    filas.append(f"| {u:.1f} | {prec:.3f} | {rec:.3f} | {f1:.3f} | {fp} | {fn} |")
tabla_umbral = ("| Umbral | Precisión (meteoro) | Recall (meteoro) | F1 macro | Falsos positivos | Falsos negativos |\n"
                "|---|---|---|---|---|---|\n" + "\n".join(filas))

# matriz de confusión (imagen)
plt.figure(figsize=(4.5, 4))
plt.imshow(cm, cmap="Blues")
plt.xticks([0, 1], nombres)
plt.yticks([0, 1], nombres)
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.title(f"Matriz de confusión (test, umbral {UMBRAL})")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
plt.tight_layout()
plt.savefig(salida / "matriz_confusion.png", dpi=150)
plt.close()

# todas las predicciones del test (para reutilizarlas en otros análisis)
with open(salida / "predicciones.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["archivo", "real", "predicho", "p_meteoro"])
    for i in range(len(y_true)):
        w.writerow([rutas_test[i], nombres[y_true[i]], nombres[y_pred[i]], f"{probs[i]:.3f}"])

# errores: csv y copia de las imágenes (las más seguras pero equivocadas primero)
err = np.where(y_pred != y_true)[0]
err = err[np.argsort(-np.abs(probs[err] - UMBRAL))]

carpeta_err = salida / "errores_test"
if carpeta_err.exists():
    shutil.rmtree(carpeta_err) # evita que queden imágenes de una corrida anterior
carpeta_err.mkdir()

with open(salida / "errores.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["archivo", "real", "predicho", "tipo", "p_meteoro"])
    for k, i in enumerate(err):
        ruta = Path(rutas_test[i])
        tipo = "falso_positivo" if y_pred[i] == 1 else "falso_negativo"
        w.writerow([str(ruta), nombres[y_true[i]], nombres[y_pred[i]], tipo, f"{probs[i]:.3f}"])
        if k < 30:
            shutil.copy(ruta, carpeta_err / f"{tipo}_{k:02d}_{ruta.name}")

# resumen
n_met = int(y_true.sum())
n_fp = int(((y_pred == 1) & (y_true == 0)).sum())
n_fn = int(((y_pred == 0) & (y_true == 1)).sum())

md = f"""# Evaluación en el conjunto de prueba

- Pesos: `{a.pesos}` (efficientnet_b0 con Dropout 0.5), tamaño 128x128
- Partición: semilla {a.semilla}, train={n_train} / val={n_val} / test={n_test}
- Test: {n_met} de `{a.clase_meteoro}` y {len(y_true) - n_met} de `{otra}`
- Umbral: {UMBRAL}

**F1 macro: {puntual["F1 macro"]:.3f}**

```
{reporte}```

Matriz de confusión (filas = real, columnas = predicho; orden: {otra}, {a.clase_meteoro}):

```
{cm}
```

Errores totales: {len(err)} (falsos positivos: {n_fp}, falsos negativos: {n_fn}).
Lista completa en `errores.csv`, copias de las 30 imágenes donde el modelo se equivocó con más seguridad en `errores_test/`. Predicciones de todo el test en `predicciones.csv`.

## Intervalos de confianza

Se remuestreó el test con reemplazo {N_BOOTSTRAP} veces y se tomaron los percentiles 2.5 y 97.5. Estos intervalos miden la incertidumbre por el tamaño del test.

{tabla_ic}

## Efecto del umbral

{tabla_umbral}
"""
(salida / "metricas.md").write_text(md, encoding="utf-8")
print(md)
print(f"Archivos guardados en {salida}/")