# Predicción de Popularidad Digital (Dataset Mashable)

> *Nota: Este notebook corresponde a una evaluación integral y contiene dos proyectos: 1) Clasificación de noticias falsas (NLP + Word2Vec + LSTM) y 2) Predicción de popularidad digital en Mashable (XGBoost y modelos de ensamble).*

Modelo de aprendizaje automático desarrollado en Python para predecir el volumen de compartidos (*shares*) de artículos digitales publicados en Mashable.

## Objetivo
Comparar distintos algoritmos de regresión y redes neuronales para predecir el alcance de artículos en redes sociales, aplicando un flujo riguroso de limpieza, selección de variables y validación.

## Metodología y Limpieza de Datos
- Depuración de nombres de columnas y eliminación de variables no predictivas (`url`, `timedelta`).
- Detección y eliminación de valores atípicos (*outliers*) en la variable objetivo (`shares`) mediante rango intercuartílico (IQR).
- Reducción de dimensionalidad eliminando **15 variables** con alta colinealidad (`|r| > 0.7`).
- Estandarización de variables y división **67% entrenamiento / 33% prueba**.

## Resultados Principales
El modelo **XGBoost** obtuvo el mejor desempeño en el conjunto de prueba, superando a Random Forest, Bagging heterogéneo y una Red Neuronal con Dropout:
- **RMSE:** `1.014,87`
- **MAE:** `750,76`

## Tecnologías Utilizadas
`Python` • `Pandas` • `NumPy` • `Scikit-Learn` • `XGBoost` • `TensorFlow/Keras` • `Jupyter Notebook`
