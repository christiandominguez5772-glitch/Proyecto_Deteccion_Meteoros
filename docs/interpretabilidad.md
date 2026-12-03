# Interpretabilidad (Grad-CAM)


## Configuración

- Modelo: EfficientNet-B0.
- Explicación: `logit(meteoro) - logit(no meteoro)`. Zonas rojas empujan hacia "meteoro".
- Partición de test: semilla 42, 1051 imágenes, umbral 0.5.
- Tamaño de grupos: TP=552, TN=448, FP=31, FN=20.


## Galería de figuras

Las imágenes se guardaron en `docs/figuras/`:

- `gradcam_tp.png` (aciertos: meteoro predicho como meteoro)
- `gradcam_tn.png` (aciertos: no meteoro predicho como no meteoro)
- `gradcam_fp.png` (falsas alarmas)
- `gradcam_fn.png` (meteoros perdidos)

### TP (meteoro predicho como meteoro)
![Grad-CAM TP](figuras/gradcam_tp.png)

Observación: el modelo sí toma mayor relevancia en la estela a la hora de la clasificación.

### TN (no meteoro predicho como no meteoro)
![Grad-CAM TN](figuras/gradcam_tn.png)

Observación: en varias de las fotos no hay ningún punto de calor que indique que el modelo le dio relevancia a algo, en otros casos, toma una estela muy alargada e igualmente clasifica como no meteoro.

### FP (falsas alarmas)
![Grad-CAM FP](figuras/gradcam_fp.png)

Observación: caso similar que con verdaderos positivos, el punto de calor se encuentra en la estela pero esta es más ancha y el modelo tiene dificultad para clasificarlo.

### FN (meteoros perdidos)
![Grad-CAM FN](figuras/gradcam_fn.png)

Observación: el modelo suele encontrar la estela o rastros de ella (se muestra con el mapa de calor) pero tiende a confundirse, esto puede ser debido a que esas imágenes tienen más nubes que las demás.

## Prueba de borrado

Se tapa el 20% de los píxeles (reemplazados por la mediana de la imagen) para medir la caída en la probabilidad.

| Condición | P(meteoro) media | % que baja del umbral |
|---|---|---|
| Sin tapar | 0.977 | 0.0 |
| Tapar zona Grad-CAM | 0.666 | 30.8 |
| Tapar zona al azar | 0.708 | 27.5 |

Al tapar la zona de Grad-CAM la probabilidad baja de 0.977 a 0.666, pero al tapar una zona al azar baja a 0.708. La diferencia es pequeña, así que la zona que marca Grad-CAM no es mucho más importante para el modelo que cualquier otra.


## Análisis de bordes

Fracción de la masa del mapa que cae en los 16 px de borde. Referencia uniforme: 43.8 %.

| Grupo | Fracción de masa en el borde |
|---|---|
| TP | 0.381 |
| TN | 0.602 |
| FP | 0.396 |
| FN | 0.497 |

En TP y FP el mapa se concentra más en el centro (menos que la referencia). En TN y FN pesa más el borde.


## Conclusiones

- Cuando el modelo acierta un meteoro, mira sobre todo el centro de la imagen.
- En las imágenes sin meteoro y en los meteoros que se pierden, mira más los bordes.
- La prueba de borrado no muestra una diferencia clara entre la zona de Grad-CAM y una zona al azar.

Limitaciones: Grad-CAM es una explicación aproximada y de baja resolución, y el grupo FN tiene solo 20 imágenes.