# Evaluación en el conjunto de prueba

- Pesos: `models/best.pth` (efficientnet_b0 con Dropout 0.5), tamaño 128x128
- Partición: semilla 42, train=4897 / val=1049 / test=1051
- Test: 572 de `meteor` y 479 de `non_meteor`
- Umbral: 0.5

**F1 macro: 0.951**

```
              precision    recall  f1-score   support

  non_meteor      0.957     0.935     0.946       479
      meteor      0.947     0.965     0.956       572

    accuracy                          0.951      1051
   macro avg      0.952     0.950     0.951      1051
weighted avg      0.952     0.951     0.951      1051
```

Matriz de confusión (filas = real, columnas = predicho; orden: non_meteor, meteor):

```
[[448  31]
 [ 20 552]]
```

Errores totales: 51 (falsos positivos: 31, falsos negativos: 20).
Lista completa en `errores.csv`, copias de las 30 imágenes donde el modelo se equivocó con más seguridad en `errores_test/`. Predicciones de todo el test en `predicciones.csv`.

## Intervalos de confianza

Se remuestreó el test con reemplazo 1000 veces y se tomaron los percentiles 2.5 y 97.5. Estos intervalos miden la incertidumbre por el tamaño del test.

| Métrica | Valor en test | IC 95% |
|---|---|---|
| F1 macro | 0.951 | 0.937 a 0.964 |
| Recall meteoro | 0.965 | 0.950 a 0.979 |
| Precisión meteoro | 0.947 | 0.928 a 0.965 |
| Tasa FP | 0.065 | 0.043 a 0.087 |
| ROC-AUC | 0.985 | 0.979 a 0.991 |
| PR-AUC | 0.986 | 0.979 a 0.992 |

## Efecto del umbral

| Umbral | Precisión (meteoro) | Recall (meteoro) | F1 macro | Falsos positivos | Falsos negativos |
|---|---|---|---|---|---|
| 0.3 | 0.924 | 0.979 | 0.944 | 46 | 12 |
| 0.4 | 0.939 | 0.976 | 0.952 | 36 | 14 |
| 0.5 | 0.947 | 0.965 | 0.951 | 31 | 20 |
| 0.6 | 0.955 | 0.955 | 0.950 | 26 | 26 |
| 0.7 | 0.963 | 0.948 | 0.951 | 21 | 30 |
| 0.8 | 0.966 | 0.932 | 0.945 | 19 | 39 |
| 0.9 | 0.968 | 0.893 | 0.926 | 17 | 61 |
