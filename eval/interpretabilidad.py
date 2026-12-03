"""
Interpretabilidad del modelo de meteoros con Grad-CAM.

    python eval/interpretabilidad.py

Genera:
    - Imágenes en docs/figuras/
"""


import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms

# rutas y argumentos
raiz = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()

p = argparse.ArgumentParser()
p.add_argument("--pesos", default=str(raiz / "models" / "best.pth"))
p.add_argument("--datos", default=str(raiz / "data" / "limpio"))
p.add_argument("--propias", default=str(raiz / "data" / "propias"))
p.add_argument("--clase_meteoro", default="meteor")
p.add_argument("--semilla", type=int, default=42)
p.add_argument("--capa", type=int, default=-1)
p.add_argument("--n", type=int, default=6)
p.add_argument("--salida", default=str(raiz / "docs"))
a = p.parse_known_args()[0]

umbral = 0.5
tam = 128
frac_borrado = 0.20
banda_borde = 16

docs = Path(a.salida)
figuras = docs / "figuras"
figuras.mkdir(parents=True, exist_ok=True)

torch.manual_seed(a.semilla)
rng = np.random.default_rng(a.semilla)

# carga de datos y modelo
base_dataset = datasets.ImageFolder(root=a.datos, transform=None)
clases = base_dataset.classes

if len(clases) != 2 or a.clase_meteoro not in clases:
    raise SystemExit(f"se esperaban 2 clases con '{a.clase_meteoro}'. encontradas: {clases}")

idx_meteoro = clases.index(a.clase_meteoro)
otra = clases[1 - idx_meteoro]
nombres = [otra, a.clase_meteoro]

n_total = len(base_dataset)
n_train = int(0.7 * n_total)
n_val = int(0.15 * n_total)
n_test = n_total - n_train - n_val

_, _, test_sub = random_split(
    base_dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(a.semilla)
)
test_idx = list(test_sub.indices)

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((tam, tam)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
dataset_tf = datasets.ImageFolder(root=a.datos, transform=val_transform)

modelo = models.efficientnet_b0(weights=None)
modelo.classifier[0] = nn.Dropout(p=0.5)
modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, 2)
modelo.load_state_dict(torch.load(a.pesos, map_location="cpu", weights_only=True))
modelo.eval()

media = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def a_gris(x):
    return (x[0] * std[0] + media[0]).clamp(0, 1).numpy()

# implementacion de grad-cam
class GradCAM:
    def __init__(self, modelo, capa):
        self.modelo = modelo
        self.act = None
        capa.register_forward_hook(self._guardar)

    def _guardar(self, modulo, entrada, salida):
        self.act = salida

    def __call__(self, x, idx_pos):
        with torch.enable_grad():
            logits = self.modelo(x)
            score = logits[:, idx_pos] - logits[:, 1 - idx_pos]
            grads = torch.autograd.grad(score.sum(), self.act)[0]
        pesos = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * self.act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam / (cam.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return cam[:, 0].detach().numpy(), logits.detach()

gradcam = GradCAM(modelo, modelo.features[a.capa])

# calculo de gradcam para test
loader = DataLoader(Subset(dataset_tf, test_idx), batch_size=32, shuffle=False, num_workers=0)
cams = np.zeros((n_test, tam, tam), dtype=np.float32)
probs = np.zeros(n_test, dtype=np.float32)
y_true = np.zeros(n_test, dtype=int)

k = 0
for x, y in loader:
    cam, logits = gradcam(x, idx_meteoro)
    b = len(y)
    cams[k:k + b] = cam
    probs[k:k + b] = torch.softmax(logits, 1)[:, idx_meteoro].numpy()
    y_true[k:k + b] = (y == idx_meteoro).numpy().astype(int)
    k += b

y_pred = (probs >= umbral).astype(int)

grupos_idx = {
    "TP": np.where((y_true == 1) & (y_pred == 1))[0],
    "TN": np.where((y_true == 0) & (y_pred == 0))[0],
    "FP": np.where((y_true == 0) & (y_pred == 1))[0],
    "FN": np.where((y_true == 1) & (y_pred == 0))[0],
}

def elegir(grupo, n):
    idx = grupos_idx[grupo]
    if grupo in ("FP", "FN"):
        return idx[np.argsort(-np.abs(probs[idx] - umbral))][:n]
    return rng.choice(idx, size=min(n, len(idx)), replace=False) if len(idx) else idx

# generacion de figuras
def dibujar(items, titulo, ruta):
    n = max(len(items), 1)
    fig, ax = plt.subplots(2, n, figsize=(2.3 * n, 5.2), squeeze=False)
    for j in range(n):
        for i in range(2):
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
    for j, (img, cam, txt) in enumerate(items):
        ax[0, j].imshow(img, cmap="gray", vmin=0, vmax=1)
        ax[0, j].set_title(txt, fontsize=7)
        ax[1, j].imshow(img, cmap="gray", vmin=0, vmax=1)
        ax[1, j].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax[0, 0].set_ylabel("original", fontsize=9)
    ax[1, 0].set_ylabel("grad-cam", fontsize=9)
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)

def texto(i):
    return f"real: {nombres[y_true[i]]}\npred: {nombres[y_pred[i]]}\np(meteoro)={probs[i]:.2f}"

for g in ["TP", "TN", "FP", "FN"]:
    sel = elegir(g, a.n)
    items = [(a_gris(dataset_tf[test_idx[i]][0]), cams[i], texto(i)) for i in sel]
    dibujar(items, f"{g} (n={len(grupos_idx[g])})", figuras / f"gradcam_{g.lower()}.png")

# prueba de borrado
def mascara_topk(mapa, frac):
    b = mapa.shape[0]
    k = int(frac * mapa[0].numel())
    top = mapa.reshape(b, -1).topk(k, dim=1).indices
    m = torch.zeros(b, mapa[0].numel(), dtype=torch.bool)
    m.scatter_(1, top, True)
    return m.reshape(mapa.shape)

def tapar(x, mascara):
    med = x.flatten(2).median(dim=2).values.view(x.shape[0], 3, 1, 1)
    return torch.where(mascara.unsqueeze(1), med.expand_as(x), x)

def p_meteoro(x):
    with torch.no_grad():
        return torch.softmax(modelo(x), 1)[:, idx_meteoro].numpy()

def prueba_borrado(indices, repeticiones=5):
    p0, p_cam, p_azar = [], [], []
    g = torch.Generator().manual_seed(a.semilla)
    for ini in range(0, len(indices), 32):
        lote = indices[ini:ini + 32]
        x = torch.stack([dataset_tf[test_idx[i]][0] for i in lote])
        c = torch.from_numpy(cams[lote])
        p0.append(p_meteoro(x))
        p_cam.append(p_meteoro(tapar(x, mascara_topk(c, frac_borrado))))
        azar = []
        for _ in range(repeticiones):
            alea = torch.rand(c.shape, generator=g)
            azar.append(p_meteoro(tapar(x, mascara_topk(alea, frac_borrado))))
        p_azar.append(np.mean(azar, axis=0))
    return np.concatenate(p0), np.concatenate(p_cam), np.concatenate(p_azar)

tp = grupos_idx["TP"]
p0, p_cam, p_azar = prueba_borrado(tp)
borrado = {
    "n": len(tp),
    "original": p0.mean(),
    "tapar_gradcam": p_cam.mean(),
    "tapar_azar": p_azar.mean(),
    "cambia_gradcam": float((p_cam < umbral).mean()),
    "cambia_azar": float((p_azar < umbral).mean()),
}

# prueba de borde
banda = np.zeros((tam, tam), dtype=bool)
banda[:banda_borde, :] = banda[-banda_borde:, :] = True
banda[:, :banda_borde] = banda[:, -banda_borde:] = True
area_borde = banda.mean()

masa_total = cams.sum(axis=(1, 2))
masa_borde = (cams * banda).sum(axis=(1, 2))
borde = {}
for g, idx in grupos_idx.items():
    v = idx[masa_total[idx] > 0]
    borde[g] = float((masa_borde[v] / masa_total[v]).mean()) if len(v) else float("nan")

print("resultados gradcam")
print(f"tamaño test: {n_test} imagenes")
print(f"tp={len(grupos_idx['TP'])}, tn={len(grupos_idx['TN'])}, fp={len(grupos_idx['FP'])}, fn={len(grupos_idx['FN'])}")

print("\nprueba de borrado:")
print(f"n = {borrado['n']} (solo tp)")
print(f"{'condicion':<20} | {'p(meteoro)':<12} | {'% cae del umbral'}")
print(f"{'sin tapar':<20} | {borrado['original']:<12.3f} | {0.0:.1f}%")
print(f"{'tapar grad-cam':<20} | {borrado['tapar_gradcam']:<12.3f} | {100 * borrado['cambia_gradcam']:.1f}%")
print(f"{'tapar al azar':<20} | {borrado['tapar_azar']:<12.3f} | {100 * borrado['cambia_azar']:.1f}%")

print("\nanalisis de borde:")
print(f"referencia uniforme: {100 * area_borde:.1f}% del area")
print(f"{'grupo':<10} | {'fraccion masa en borde'}")
for g in ["TP", "TN", "FP", "FN"]:
    print(f"{g:<10} | {borde[g]:.3f}")

print(f"\nfiguras guardadas en: {figuras}/")