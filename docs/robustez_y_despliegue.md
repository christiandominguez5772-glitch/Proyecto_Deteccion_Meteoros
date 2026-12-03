# Robustez y despliegue

## 1. Objetivo

En esta parte se evalúa qué tan bien responde el modelo cuando las imágenes presentan diferentes condiciones visuales y se analiza su rendimiento al utilizarlo en una aplicación en tiempo real.

También se realiza una comparación entre el modelo original de PyTorch y su versión exportada a ONNX, con el objetivo de reducir el tiempo de procesamiento.

## 2. Pruebas de robustez

Se realizaron diferentes pruebas utilizando el conjunto de prueba original para observar cómo afectan algunas alteraciones visuales al rendimiento del modelo.

Se utilizó el F1 macro como métrica principal para comparar los resultados, ya que permite evaluar el desempeño de ambas clases.

El resultado original, sin modificaciones, fue de 0.951.

### Resultados

| Prueba | F1 macro |
|---|---:|
| Original | 0.951 |
| Brillo × 0.5 | 0.878 |
| Brillo × 1.5 | 0.937 |
| Contraste × 0.5 | 0.909 |
| Desenfoque | 0.936 |
| Ruido gaussiano | 0.876 |
| JPEG calidad 20 | 0.852 |
| Rotación 15 grados | 0.824 |

### Interpretación

Los resultados muestran que el modelo no responde de la misma manera ante todas las condiciones.

Las alteraciones que más afectaron el rendimiento fueron:

- Rotación: presentó la mayor disminución, pasando de 0.951 a 0.824.
- Compresión JPEG: redujo el F1 macro a 0.852.
- Ruido gaussiano: obtuvo un resultado de 0.876.
- Cambios de brillo: el brillo reducido tuvo un efecto mayor que el brillo aumentado.

Esto indica que el modelo es sensible a ciertas modificaciones de las imágenes, especialmente cuando cambian su orientación o pierden calidad.

Aunque el modelo obtuvo buenos resultados con las imágenes originales, estas pruebas muestran que todavía existen condiciones en las que puede cometer más errores.

## 3. Optimización y comparación de latencia

Para utilizar el modelo en una aplicación en tiempo real se realizó una exportación de PyTorch a ONNX Runtime.

El objetivo fue reducir la latencia de cada predicción y permitir que el sistema procese imágenes de manera más rápida.

Se compararon ambas versiones utilizando la misma entrada de 1 × 3 × 128 × 128 píxeles y el mismo hardware.

### Configuración de la prueba

- Hardware: CPU Intel de 12 núcleos.
- GPU: no utilizada.
- Entrada: 1 × 3 × 128 × 128 píxeles.
- Repeticiones: 100.

### Resultados

| Modelo | Latencia media | Latencia p95 | FPS | Tamaño |
|---|---:|---:|---:|---:|
| PyTorch (.pt) | 20.5 ms | 42.8 ms | 48.8 | 16.3 MB |
| ONNX Runtime (.onnx) | 4.0 ms | 4.9 ms | 248.2 | 16.0 MB |

### Interpretación

La versión de ONNX obtuvo una latencia media de 4 ms, mientras que PyTorch obtuvo 20.5 ms.

Esto representa una reducción aproximada del 80.5% en la latencia media y un procesamiento del modelo aproximadamente 5.1 veces más rápido.

El tamaño del modelo cambió ligeramente, de 16.3 MB a 16.0 MB. Por lo tanto, la principal mejora obtenida fue en la velocidad de procesamiento y no en la reducción del tamaño.

## 4. Aplicación en tiempo real

La versión exportada a ONNX se utiliza en la aplicación desarrollada con Python y OpenCV.

El sistema permite utilizar diferentes fuentes de entrada:

- Cámara web.
- Archivos de video.
- Carpetas con imágenes.

Durante la ejecución se muestra:

- Clasificación del cuadro: METEORO, POSIBLE o SIN METEORO.
- Probabilidad estimada por el modelo.
- Umbral de confianza.
- Latencia de procesamiento.
- FPS.

También se permite modificar el umbral de confianza mientras la aplicación está funcionando.

### Clasificación según el umbral

El sistema utiliza tres posibles resultados:

- **METEORO:** cuando la probabilidad supera el umbral establecido.
- **POSIBLE:** cuando la probabilidad se encuentra cerca del umbral.
- **SIN METEORO:** cuando la probabilidad se encuentra por debajo del rango establecido.

Esto permite ajustar el comportamiento del sistema dependiendo de si se busca reducir los meteoros no detectados o las falsas alarmas.

## 5. Manejo de limitaciones

Durante las pruebas se identificaron algunas condiciones que pueden afectar el funcionamiento:

- Imágenes con demasiado ruido o compresión.
- Cambios importantes en la orientación.
- Diferencias de brillo y contraste.
- Imágenes provenientes de cámaras diferentes a las utilizadas durante el entrenamiento.

El umbral también influye en el resultado. Un valor menor permite identificar más meteoros, pero puede generar más falsas alarmas. Un valor mayor reduce las falsas alarmas, aunque también puede provocar que algunos meteoros no sean detectados.

Por esta razón, el sistema permite modificar el umbral dependiendo de las necesidades de uso.

## 6. Conclusiones

Las pruebas realizadas muestran que el modelo tiene un buen desempeño con las imágenes originales, pero puede perder precisión cuando se presentan alteraciones visuales importantes.

La exportación a ONNX permitió mejorar considerablemente la velocidad de procesamiento, haciendo más viable su utilización en una aplicación en tiempo real.

Sin embargo, la velocidad no significa que el modelo sea completamente robusto. Todavía existen limitaciones relacionadas con la calidad de las imágenes, las condiciones de captura y la generalización a otros escenarios.

Como trabajo futuro se considera ampliar las pruebas con imágenes de diferentes cámaras y condiciones, además de explorar nuevas estrategias para mejorar la robustez del modelo y su despliegue.