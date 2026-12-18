# Examen Machine Learning I – Ames Housing

**Autor:** Fabián Esteban Soto
**Carrera:** Ingeniería en Inteligencia Artificial – Universidad Mayor

## Dataset
- **Nombre:** Ames Housing (House Prices – Advanced Regression Techniques)
- **Fuente:** Kaggle
- **URL:** https://www.kaggle.com/c/house-prices-advanced-regression-techniques
- **Tamaño:** 1.460 filas y 81 columnas
- **Variable objetivo:** SalePrice (precio de venta en USD)
- **Tipo de tarea:** Regresión

## Metodología
1. **EDA:** análisis de nulos (se eliminaron 4 columnas con más de 80% de nulos), outliers con IQR (tratados con clip), asimetría de SalePrice (skewness 1,88), por lo que se usó log1p, y correlaciones de Pearson.
2. **Preprocesamiento sin leakage:** train/test 80/20 (random_state=42) y ColumnTransformer con SimpleImputer, OneHotEncoder, OrdinalEncoder y StandardScaler, ajustado solo sobre X_train.
3. **No supervisado:** PCA (28 componentes, 80,1% de varianza) y K-Means con K entre 2 y 10, eligiendo K=3 por Silhouette e interpretabilidad.
4. **Supervisado:** Ridge y Random Forest con GridSearchCV (cv=5).
5. **Interpretación:** coeficientes de Ridge, análisis de las 10 casas con mayor error y conclusiones.

## Resultados (conjunto de test)

| Modelo | RMSE | MAE | R² | MAPE (%) | Tiempo entrenamiento (s) |
|---|---|---|---|---|---|
| **Ridge (alpha=10)** | **25194.5495** | **16116.9943** | **0.9172** | **9.4990** | **2.3364** |
| Random Forest | 28853.8020 | 17407.4625 | 0.8915 | 10.2317 | 209.3973 |

**Mejor modelo:** Ridge, con menor error, sin sobreajuste y unas 90 veces más rápido.

## Video
🎥 Enlace al video: https://drive.google.com/file/d/1WQI8m7Vyv3tI89087Fnwjr_xQyBNV9hO/view?usp=sharing

## Cómo reproducir
Instala las dependencias con `pip install -r requirements.txt` y ejecuta el notebook `ML1_Examen_Soto_Fabian.ipynb`.

## Estructura del repositorio
- `ML1_Examen_Soto_Fabian.ipynb`: notebook ejecutado
- `figures/`: gráficos generados (dpi=150)
- `resultados_modelos.csv`: tabla comparativa de modelos
- `requirements.txt`: dependencias (pip freeze)

## Declaración de uso de IA
Para este examen usé IA generativa (Claude, de Anthropic) como apoyo para generar y corregir código, redactar textos en Markdown y preparar la explicación del video. Revisé, ejecuté y comprendí todo el contenido entregado.
