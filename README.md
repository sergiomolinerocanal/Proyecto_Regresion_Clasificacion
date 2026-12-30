# Proyecto de Regresión y Clasificación: rendimiento de alumnos

**Autor:** Sergio Molinero Canal
**Programa:** DATA & ANALYTICS V3 (ThePower)

Proyecto del módulo «Regresión y clasificación». A partir de un dataset de 1.000 alumnos se abordan dos problemas de aprendizaje supervisado:

- **Regresión:** predecir la nota final del alumno.
- **Clasificación:** predecir si el alumno aprueba o suspende, entendiendo que aprueba quien obtiene una nota final igual o superior a 60.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `rendimiento_alumnos.ipynb` | Notebook completo: EDA, preprocesamiento, modelado y evaluación |
| `dataset_estudiantes.csv` | Dataset utilizado, con 1.000 alumnos y 11 columnas |
| `README.md` | Este informe |

## El dataset

Variables predictoras: horas de estudio semanal, nota anterior, tasa de asistencia, horas de sueño, edad, nivel de dificultad, si tiene tutor, horario de estudio preferido y estilo de aprendizaje.

Variables objetivo: `nota_final` para regresión y `aprobado` para clasificación. Como `aprobado` se deriva directamente de `nota_final` con el umbral de 60, cada una queda fuera de las predictoras del otro problema para evitar fuga de información.

## Análisis exploratorio (EDA)

- Sin filas duplicadas.
- Solo tres columnas con valores nulos: `horas_sueno` (15 %), `horario_estudio_preferido` (10 %) y `estilo_aprendizaje` (5 %).
- La nota final media es 71,44, con desviación típica de 9,56 y valores entre 30 y 100.
- Las variables más relacionadas con la nota final son las horas de estudio semanal (r = 0,51), la nota anterior (r = 0,47) y la tasa de asistencia (r = 0,32). La edad y las horas de sueño apenas muestran relación lineal.
- Entre las categóricas destaca tener tutor: nota media de 75,3 y 95,8 % de aprobados, frente a 68,8 y 85,8 % sin tutor.
- La clasificación está desbalanceada: 898 aprobados (89,8 %) frente a 102 suspensos (10,2 %). Predecir siempre «aprobado» ya daría un 89,8 % de accuracy, por lo que la evaluación se apoya también en precisión, recall, F1 y ROC AUC.

## Preprocesamiento

- Única partición train/test (800/200), estratificada por `aprobado` y compartida por ambos problemas, con semilla fija (`random_state=42`) para que sea reproducible.
- Variables numéricas: imputación de nulos con la mediana y escalado con `StandardScaler`.
- `nivel_dificultad`: imputación con la moda y codificación ordinal (Fácil, Medio, Difícil).
- Resto de categóricas: imputación con la moda y codificación one-hot.
- Todo el preprocesamiento va dentro de un `Pipeline` ajustado únicamente con los datos de entrenamiento, para evitar fuga de información desde el conjunto de prueba. De 9 columnas originales se pasa a 15 tras la transformación.

## Regresión: predicción de la nota final

Comparación de modelos con validación cruzada de 5 folds sobre train, usando el RMSE:

| Modelo | RMSE medio (CV) |
|---|---:|
| Lasso | 7,598 |
| Ridge | 7,640 |
| Regresión lineal | 7,641 |
| Random Forest | 7,856 |

El modelo elegido es **Lasso**. En el conjunto de prueba obtiene:

- **MAE:** 6,09 puntos de nota
- **RMSE:** 7,42 puntos de nota
- **R²:** 0,400

Es decir, explica en torno al 40 % de la variación de la nota final y se equivoca de media por unos 6 puntos. Las variables con mayor peso son las horas de estudio semanal, la nota anterior y la tasa de asistencia; el nivel de dificultad resta nota al aumentar. Lasso deja a cero el horario de estudio preferido y casi todo el estilo de aprendizaje.

## Clasificación: predicción de aprobado

Comparación de modelos con validación cruzada de 5 folds sobre train:

| Modelo | ROC AUC medio | F1 macro medio |
|---|---:|---:|
| Regresión logística | 0,805 | 0,578 |
| Logística balanceada | 0,802 | 0,598 |
| Gradient Boosting | 0,794 | 0,623 |
| Random Forest balanceado | 0,787 | 0,491 |

El modelo base (umbral 0,5) alcanzaba una accuracy de 0,915 en test, pero solo detectaba 3 de los 20 suspensos: es el efecto del desbalanceo de clases. El modelo con pesos balanceados detectaba 13 de 20, pero marcaba como suspensos a 52 alumnos que aprobaban.

La solución adoptada es ajustar el **umbral de decisión a 0,7**, elegido por validación cruzada sobre train por ser el que mejor F1 macro obtiene. El modelo final, una regresión logística con ese umbral, obtiene en test:

- **Accuracy:** 0,885
- **ROC AUC:** 0,811
- Detecta **8 de los 20 suspensos** (recall 0,400), con una precisión de 0,421 en esa clase: de los 19 alumnos señalados como riesgo, 8 suspenden realmente.

## Conclusiones

- En regresión, Lasso es el mejor modelo, con un error medio de unos 6 puntos de nota. Las horas de estudio, la nota anterior y la asistencia son los factores que más pesan.
- En clasificación, el principal aprendizaje ha sido que con clases desbalanceadas la accuracy engaña: el modelo que parecía mejor apenas detectaba suspensos. Ajustar el umbral da un equilibrio más útil si el objetivo es identificar alumnos que podrían necesitar apoyo.
- Como líneas de mejora: un ajuste de hiperparámetros más amplio, más datos de alumnos suspensos para equilibrar la clasificación y validación con datos de cursos posteriores.

## Cómo ejecutar el notebook

1. Descargar el repositorio completo, manteniendo `rendimiento_alumnos.ipynb` y `dataset_estudiantes.csv` en la misma carpeta.
2. Abrir el notebook con Jupyter, VS Code o Google Colab.
3. Ejecutar todas las celdas en orden (Restart & Run All). La semilla fija hace que los resultados sean reproducibles.

Librerías utilizadas: `numpy`, `pandas`, `matplotlib`, `seaborn` y `scikit-learn`.
