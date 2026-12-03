# Model Card: Detector de meteoros


## 1. Detalles del modelo

- Tarea: clasificación binaria de imágenes de cielo nocturno (meteoro / no meteoro).
- Arquitectura: EfficientNet-B0 (`torchvision`) con pesos de ImageNet y fine-tuning completo. La última capa se reemplazó por 2 salidas y se usa `Dropout(0.5)`.
- Entrada: imagen en escala de grises replicada a 3 canales, redimensionada a 128x128 y normalizada con ImageNet.
- Salida: probabilidad de meteoro (softmax) comparada con un umbral, 0.5 por defecto y ajustable en la demo.
- Entrenamiento: Adam y `CrossEntropyLoss`, 8 épocas, semilla 42. Se conservan los pesos de la mejor época en validación. Entrenado en Google Colab (GPU).
- Formatos: PyTorch (`best.pth`) y ONNX (`app/modelo.onnx`).
- Versión: v1.0, diciembre 2026. Licencia MIT.
- Autor: Christian Alejandro Dominguez Garcia - 221457728.


## 2. Usos previstos

- Observatorios y aficionados a la astronomía que capturan brillos o destellos y necesitan separar los meteoros de las falsas alarmas.
- Priorizar cuadros para revisión: el modelo sugiere y una persona confirma.

## 3. Usos no previstos

- Decisiones automáticas sin revisión humana.
- Mediciones científicas (trayectoria, brillo, velocidad).
- Cámaras o condiciones distintas a las del dataset: en imágenes propias el F1 macro cayó a 0.437.
- Detectar otros fenómenos (satélites, aviones, rayos). 

## 4. Datos

- Fuente: Shirasuna, V. Y., & Gradvohl, A. L. S. (2023). Image dataset for the creation of an automatic system for meteor fall detection (Version 0.1) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7830132
- Origen de las imágenes: redes BRAMON, UKMON y BOAM, tomadas entre 2014 y 2023.
- Se usó solo `CroppedImages`: 6,997 imágenes tras limpieza (3,849 meteoro y 3,148 no meteoro).
- Partición: 70 / 15 / 15 al azar con semilla 42 (4,897 / 1,049 / 1,051).
- Son fotos de cielo, no contienen rostros ni datos personales.

Ficha completa: [`docs/datasheet.md`]pendiente


## 5. Desempeño

Conjunto de prueba, umbral 0.5:

| Métrica | Valor | IC 95 % |
|---|---|---|
| F1 macro | 0.951 | 0.937 – 0.964 |
| Recall (meteoro) | 0.965 | 0.950 – 0.979 |
| Precisión (meteoro) | 0.947 | 0.928 – 0.965 |
| Tasa de falsos positivos | 0.065 | 0.043 – 0.087 |
| ROC-AUC | 0.985 | 0.979 – 0.991 |

Errores: 31 falsos positivos y 20 falsos negativos (de 1,051). 
Latencia en CPU: 20.5 ms con PyTorch y 4.0 ms con ONNX Runtime.


## 6. Limitaciones y sesgos

Limitaciones:

- No generaliza fuera del dataset: con 20 imágenes propias el F1 macro fue 0.437 (recall 0.30, falsos positivos 0.40). Son pocas imágenes, pero indica que el modelo probablemente aprendió condiciones del dataset.
- Sensible a rotación (F1 0.824 con 15 grados), compresión JPEG (0.852) y ruido (0.876).
- La partición fue al azar: si hay cuadros del mismo video o noche en varias particiones, la métrica de prueba puede ser optimista.
- Solo clasifica, no localiza el meteoro.

Sesgos identificados (`eval/auditoria_subgrupos.ipynb`):

- Brillo y contraste altos: el recall baja 6.6 y 6.8 pp en esos terciles, se pierden más meteoros en imágenes claras.
- Resolución 1280x696: F1 macro 0.921 y precisión 0.867, el más bajo entre los grupos grandes.
- Atajo por color: en la exploración la saturación y el modo de color separaban las clases. Se corrigió pasando todo a gris.

## 7. Mitigaciones

- Todo el dataset se convirtió a escala de grises para quitar el atajo del color.
- La demo tiene una zona "POSIBLE" (de `umbral - 0.15` al umbral) y un umbral ajustable en vivo, así los casos dudosos pasan a revisión.
- Si perder un meteoro es lo más costoso, bajar el umbral a 0.4.
- Revisión humana de lo que el modelo marque.
- Trabajo futuro: aumento de datos (rotación, ruido, JPEG), partición por fuente o fecha y más imágenes propias.


## 8. Consideraciones éticas

- No se usan datos personales. El dataset es CC BY 4.0 y se cita en el README.
- Es una herramienta de apoyo y no debe utilizarse en contextos científicos sin supervisión humana.

Más contexto: [README](README.md) y `docs/informe_etico.pdf`.