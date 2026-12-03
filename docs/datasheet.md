# Datasheet: Dataset de detección de meteoros

## 1. Información general

- **Nombre:** Image dataset for the creation of an automatic system for meteor fall detection.
- **Autores:** Shirasuna, V. Y., & Gradvohl, A. L. S.
- **Año:** 2023.
- **Fuente:** [Zenodo](https://doi.org/10.5281/zenodo.7830132).
- **Versión:** 0.1.
- **Licencia:** CC BY 4.0.
- **Uso:** Clasificación de imágenes de cielo nocturno para identificar meteoros.

El conjunto de datos se utiliza para entrenar un modelo capaz de distinguir imágenes que contienen meteoros de aquellas que no contienen uno. Su propósito dentro del proyecto es servir como base para desarrollar un sistema automático que ayude a reducir la revisión manual de imágenes astronómicas.

## 2. Origen y recolección de los datos

El dataset original contiene imágenes obtenidas de diferentes redes de observación astronómica:

- BRAMON.
- UKMON.
- BOAM.

Las imágenes fueron recopiladas entre 2014 y 2023. Se utilizan registros de cámaras que monitorean el cielo nocturno para capturar posibles eventos meteoríticos.

Para este proyecto se utilizó una copia del archivo `Meteors.zip`, sin modificar, disponible en el Release v1.0 del repositorio.

Dentro del archivo se seleccionó únicamente la carpeta `CroppedImages`, debido a que contiene las imágenes recortadas y permite evitar la franja de información de grabación que podría introducir ruido durante el entrenamiento.

## 3. Características del conjunto de datos

Después de la limpieza se obtuvieron 6,997 imágenes, divididas en dos clases:

| Clase | Cantidad | Porcentaje |
|---|---:|---:|
| meteor | 3,849 | 55.01% |
| non_meteor | 3,148 | 44.99% |
| **Total** | **6,997** | **100%** |

La relación entre las clases es aproximadamente 1.22 a 1. Existe una mayor cantidad de imágenes de meteoros, pero la diferencia no es demasiado grande.

Las imágenes corresponden a fotografías del cielo nocturno y no contienen rostros ni información personal identificable.

## 4. Limpieza y preprocesamiento

Antes de utilizar las imágenes para el entrenamiento se realizó un proceso de limpieza y preparación:

1. Se seleccionó únicamente la carpeta `CroppedImages`.
2. Se revisaron los archivos para conservar las imágenes válidas.
3. Todas las imágenes se convirtieron a escala de grises.
4. Durante el preprocesamiento se redimensionaron a 128 × 128 píxeles.
5. Se replicó el canal de escala de grises para obtener tres canales de entrada.
6. Se aplicó la normalización correspondiente a ImageNet.

La conversión a escala de grises también ayuda a evitar que el modelo utilice diferencias de color como una característica principal para separar las clases.

Durante la exploración inicial se encontró que la saturación y el modo de color podían ayudar a distinguir las clases. Por esta razón se decidió utilizar imágenes en escala de grises.

## 5. Etiquetado y calidad de los datos

El conjunto de datos utiliza dos etiquetas principales:

- `meteor`: imágenes que contienen un meteoro.
- `non_meteor`: imágenes que no contienen un meteoro.

**Revisión manual de etiquetas:**

Durante la revisión manual de 10 imágenes se observó que la mayoría de las imágenes clasificadas como meteor presentan una estela luminosa que atraviesa parte de la imagen. Esta es una de las características visuales más frecuentes en esta clase.

Por otra parte, algunas imágenes clasificadas como non_meteor también contienen estelas o luces. En algunos casos no es posible identificar con certeza el origen de estas luces únicamente mediante la imagen.

Durante la revisión no se encontraron errores evidentes de etiquetado. Sin embargo, se identificaron algunas imágenes cuya interpretación visual puede resultar ambigua.

Es importante mencionar que la presencia de una luz o una estela por sí sola no es suficiente para confirmar que se trata de un meteoro. Por esta razón, se conservaron las etiquetas originales del conjunto de datos y no se realizaron modificaciones basadas únicamente en su apariencia.

## 6. División del conjunto de datos

Se realizó una división del conjunto de datos en tres partes:

| Conjunto | Porcentaje | Imágenes |
|---|---:|---:|
| Entrenamiento | 70% | 4,897 |
| Validación | 15% | 1,049 |
| Prueba | 15% | 1,051 |
| Total | 100% | 6,997 |

Se utilizó una semilla fija de 42 para mantener reproducible la partición.

La selección se realizó de manera aleatoria. Sin embargo, esto representa una limitación, ya que podrían existir imágenes provenientes de una misma noche o video en diferentes particiones.

Esto podría provocar que el modelo obtenga resultados mejores durante la evaluación de los que tendría al trabajar con imágenes completamente nuevas.

Para futuros experimentos se considera realizar una separación por fuente, fecha o video, con el objetivo de evaluar mejor la capacidad de generalización.

## 7. Distribución y análisis por subgrupos

También se realizó una auditoría para observar cómo cambia el desempeño del modelo dependiendo de algunas características de las imágenes.

Se encontraron los siguientes resultados:

- **Brillo:** el recall disminuye aproximadamente 6.6 puntos porcentuales en el grupo de imágenes con mayor brillo.
- **Contraste:** el recall disminuye aproximadamente 6.8 puntos porcentuales en el grupo de mayor contraste.
- **Resolución:** el grupo de imágenes con resolución 1280 × 696 obtuvo un F1 macro de 0.921 y una precisión de 0.867, siendo uno de los grupos grandes con menor desempeño.

Estos resultados muestran que algunas características visuales pueden afectar la capacidad del modelo para identificar correctamente los meteoros.

## 8. Evaluación fuera de distribución

Se realizó una prueba adicional utilizando 20 imágenes propias, divididas en:

- 10 imágenes con meteoros.
- 10 imágenes sin meteoros.

El resultado obtenido fue un F1 macro de 0.437, considerablemente menor al 0.951 obtenido en el conjunto de prueba original.

Esto indica que el modelo tiene dificultades para generalizar a imágenes provenientes de otras condiciones de captura.

La prueba es pequeña y no representa todos los escenarios posibles, pero permite identificar una limitación importante del sistema.

Se considera necesario ampliar esta evaluación utilizando más imágenes de diferentes cámaras y condiciones del cielo.

## 9. Limitaciones del conjunto de datos

Durante el desarrollo se identificaron algunas limitaciones:

- Existe una mayor cantidad de imágenes de meteoros que de imágenes sin meteoros.
- Las imágenes provienen de redes de observación específicas, por lo que no necesariamente representan todas las condiciones de una captura común.
- La partición aleatoria puede provocar similitudes entre los conjuntos de entrenamiento, validación y prueba.
- El modelo presenta dificultades con imágenes que tienen diferentes condiciones de brillo, contraste, ruido y compresión.
- La prueba con imágenes propias muestra que los resultados del conjunto original no necesariamente se mantienen en otros escenarios.

Estas limitaciones deben considerarse al utilizar el modelo fuera de las condiciones originales del conjunto de datos.

## 10. Consideraciones éticas y uso de los datos

El conjunto de datos está relacionado con observaciones astronómicas y no contiene información personal identificable, como rostros o datos privados.

Su licencia es CC BY 4.0, por lo que se debe reconocer la fuente original y a sus autores cuando se utilice o distribuya el conjunto de datos.

El modelo desarrollado tiene como objetivo apoyar la identificación de posibles meteoros y no sustituir la revisión humana ni utilizarse como única fuente para realizar conclusiones científicas.
