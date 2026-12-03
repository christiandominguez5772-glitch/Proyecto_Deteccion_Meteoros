# Detección de meteoros en imágenes

Sistema de visión por computadora que clasifica imágenes de cielo nocturno como meteoro / no meteoro y corre en tiempo real sobre cámara web, video o carpetas de imágenes.


## 1. Problema y usuario

**Problema:** Las cámaras de monitoreo del cielo generan miles de imágenes y algunos destellos se pueden confundir con meteoros cuando no lo son. La revisión manual suele ser lenta y tediosa.

**Usuario.** Observatorios y aficionados a la astronomía que capturen brillos o destellos que puedan ser confundidos y necesitan filtrar automáticamente sí son meteoros contra falsas alarmas.

**Qué hace el sistema.** Recibe un cuadro, estima la probabilidad de que contenga un meteoro y muestra el resultado en pantalla con su nivel de confianza. El umbral se ajusta en vivo.


## 2. Estudiante

Christian Alejandro Dominguez Garcia - 221457728


## 3. Conjunto de datos

- Fuente: Shirasuna, V. Y., & Gradvohl, A. L. S. (2023). Image dataset for the creation of an automatic system for meteor fall detection (Version 0.1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7830132
- Copia usada: archivo sin modificar `Meteors.zip` (340 MB) en el [Release v1.0] (https://githubcomchristiandominguez5772-glitch/Proyecto_Deteccion_Meteoros/releases/tag/v1.0) de este repositorio.
- Subconjunto: solo la carpeta `CroppedImages` (recorta la franja de datos de grabación, que sería ruido para el modelo).
- Tamaño: 6,997 tras limpieza.
- Clases: `meteor` (3,849) y `non_meteor` (3,148). Razón 1.22 a 1.
- Limpieza: todo se convierte a escala de grises. 
- Partición: 70 / 15 / 15 con semilla 42 - 4,897 entrenamiento, 1,049 validación, 1,051 prueba.

Ficha completa del conjunto: [`docs/datasheet.md`](docs/datasheet.md)

```bash
python data/descarga_dataset.py   # descarga Meteors.zip a data/
```


## 4. Arquitectura

```mermaid
flowchart LR
    A[Cuadro<br/>cámara / video / imagen] --> B[Escala de grises<br/>→ 3 canales]
    B --> C[Resize 128×128<br/>+ normalización ImageNet]
    C --> D[EfficientNet-B0<br/>preentrenada, fine-tuning<br/>Dropout 0.5]
    D --> E[Softmax<br/>P meteoro]
    E --> F{Umbral<br/>ajustable}
    F -->|≥ umbral| G[METEORO]
    F -->|umbral − 0.15 a umbral| H[POSIBLE]
    F -->|menor| I[SIN METEORO]
```

Modelo: EfficientNet-B0 con pesos de ImageNet y fine-tuning completo, la última capa se reemplazó por 2 salidas y se usa `Dropout(0.5)`. Entrenamiento con Adam y `CrossEntropyLoss`.

### Justificación

1. EfficientNet-B0 frente a ResNet-18 (mismas condiciones: 10 épocas, Adam, sin aumento de datos, notebook `src/Entrenamiento.ipynb`):

| Modelo | Mejor exactitud en validación |
|---|---|
| EfficientNet-B0 | 0.9552 |
| ResNet-18 | 0.9276 |

EfficientNet-B0 llegó más alto y en menos épocas, aunque se sobreajustó a partir de la época 4–5. Eso motivó el siguiente experimento.

2. Control del sobreajuste (`src/Experimentos.ipynb`, 8 épocas, un cambio a la vez, siempre desde los pesos de ImageNet): baseline, aumento geométrico, weight decay, learning rate más bajo, dropout, brillo/contraste y una combinación.

- Dropout 0.5 fue la mejor configuración: 0.9704 de accuracy en validación (+1 pp sobre el baseline).
- Weight decay y brillo/contraste mejoraron 0.1 pp, lo que se considera ruido.
- La combinación de configuraciones fue peor (0.9504).

La elección del modelo se hizo solo con validación. El conjunto de prueba se usó en la evaluación.

---

## 5. Resultados principales

Conjunto de prueba (1,051 imágenes, umbral 0.5):

| Métrica | Valor | IC 95 % (bootstrap, 1000 remuestreos) |
|---|---|---|
| F1 macro | 0.951 | 0.937 – 0.964 |
| Recall (meteoro) | 0.965 | 0.950 – 0.979 |
| Precisión (meteoro) | 0.947 | 0.928 – 0.965 |
| Tasa de falsos positivos | 0.065 | 0.043 – 0.087 |
| ROC-AUC | 0.985 | 0.979 – 0.991 |
| PR-AUC | 0.986 | 0.979 – 0.992 |

Matriz de confusión:

|  | Pred. non_meteor | Pred. meteor |
|---|---|---|
| Real non_meteor | 448 | 31 |
| Real meteor | 20 | 552 |

Total de errores: 51 (31 falsos positivos y 20 falsos negativos).

![Matriz de confusión](docs/figuras/matriz_confusion.png)

**Robustez:** (F1 macro sobre la prueba con perturbaciones; original = 0.951): 
- brillo ×0.5: 0.878 
- brillo ×1.5: 0.937
- contraste ×0.5: 0.909
- desenfoque: 0.936
- ruido gaussiano: 0.876
- JPEG calidad 20: 0.852 
- rotación 15 grados: 0.824

![Robustez](docs/figuras/robustez.png)

Optimización para despliegue (CPU, 100 repeticiones, entrada 1×3×128×128):

| Modelo | Latencia media (ms) | Latencia p95 (ms) | FPS (solo modelo) | Tamaño (MB) |
|---|---|---|---|---|
| PyTorch (.pt) | 20.5 | 42.8 | 48.8 | 16.3 |
| ONNX Runtime (.onnx) | 4.0 | 4.9 | 248.2 | 16.0 |

Detalle: [`docs/metricas.md`](docs/metricas.md), [`docs/latencia.md`](docs/latencia.md), efecto del umbral en `docs/metricas.md`.

## 6. Instalación y reproducción

```bash
git clone https://github.com/christiandominguez5772-glitch/Proyecto_Deteccion_Meteoros && cd Proyecto_Deteccion_Meteoros
pip install -r requirements.txt
python data/descarga_dataset.py
jupyter nbconvert --to notebook --execute --inplace notebooks/02_limpieza.ipynb src/Experimentos.ipynb
python src/evaluar.py && python src/exportar_onnx.py
```

- Semilla fija: 42 (partición y ruido de las pruebas de robustez).
- El paso 4 limpia el dataset (`data/limpio/`) y entrena el modelo final (`models/best.pth`).
- Entrenamiento en Google Colab (GPU). Los notebooks `src/Entrenamiento.ipynb` y `src/Experimentos.ipynb` se ejecutaron en Colab para los calculos más pesados. Con `EN_COLAB = True` (primera celda) el notebook pide subir el dataset limpio y descarga `best.pth` al terminar. En una máquina local con GPU poner `EN_COLAB = False`. En CPU funciona pero es mucho más lento.
- La limpieza, la evaluación, la exportación a ONNX y la demo se ejecutaron en una PC local sin GPU.
- Si no quieres reentrenar, descarga los pesos ya entrenados desde el [Release](https://github.com/christiandominguez5772-glitch/Proyecto_Deteccion_Meteoros/releases/tag/v1.0) y colócalos en `models/best.pth`
- El paso 5 genera las métricas en `docs/` y el modelo `app/modelo.onnx`.
- Los notebooks de `notebooks/` y `eval/` (exploración, robustez, auditoría por subgrupos, interpretabilidad) se pueden abrir y ejecutar en orden.


## 7. Cómo correr la demo

```bash
python app/aplicacion_tiempo_real.py --camara
```

Otras fuentes: `--video ruta.mp4` o `--imagenes carpeta/`. Teclas: q o Esc para salir.

En pantalla se muestra la etiqueta (METEORO / POSIBLE / SIN METEORO), la probabilidad, el umbral, la latencia por cuadro y los FPS. La barra "Umbral %" cambia el umbral mientras corre. 

**Hardware de la demo y de las mediciones de latencia:** CPU Intel64 Family 6 Model 141 (12 núcleos), sin GPU, usando ONNX Runtime. 

## 8. Video de respaldo

[Aplicación en video](https://drive.google.com/file/d/1krYz98mFhoeskAWWLoEfhWKc_pF1vaFZ/view?usp=sharing)

## 9. Limitaciones

- No generaliza fuera del dataset: En una prueba con 20 imágenes propias (10 con meteoro, 10 sin) el F1 macro cayó de 0.951 a 0.437. Indica que el modelo probablemente aprendió condiciones del dataset.
- Sensible a rotación, compresión y ruido: (rotación de 15 grados baja el F1 en 12.7 pp, JPEG calidad 20 baja en 9.9 pp).
- Falla más en imágenes claras y de alto contraste: el recall de meteoro baja unos 7 pp en esos terciles.
- Partición aleatoria: el conjunto se dividió al azar. Si hay cuadros del mismo video o noche en varias particiones, la métrica de prueba puede ser optimista
- Solo clasifica: no localiza el meteoro dentro del cuadro.
- Umbral fijo en 0.5 por defecto: bajarlo (0.3–0.4) reduce meteoros perdidos a costa de más falsas alarmas (ver tabla de umbrales en `docs/metricas.md`).

Ver también [`MODEL_CARD.md`](MODEL_CARD.md).


## 10. Uso de IA generativa y créditos

- IA generativa: Claude para desarrollo de código, revisiones (feedback) y documentación más formal.
- Dataset: Shirasuna, V. Y., & Gradvohl, A. L. S. (2023). Image dataset for the creation of an automatic system for meteor fall detection (Version 0.1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7830132
- Modelos preentrenados: EfficientNet-B0 y ResNet-18 de `torchvision` con pesos de ImageNet.
- Librerías: PyTorch, torchvision, scikit-learn, OpenCV, ONNX Runtime, matplotlib.
- Licencia: MIT (ver `LICENSE`).