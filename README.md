# 🎓 ICFES Saber 11° — Aprendizaje No Supervisado (Clustering)

Dashboard interactivo en **Streamlit** para explorar y comparar técnicas de **clustering** aplicadas a datos del examen **ICFES Saber 11°**.  
Incluye **K-Means**, **clustering jerárquico (Ward)**, métricas como **silueta**, visualizaciones con **PCA**, y herramientas de análisis para perfilar clusters.

---

## ✨ ¿Qué hay en este repo?

- **📊 Exploración (EDA):** distribuciones por área, violines/boxplots, correlaciones y scatter matrix.
- **🔍 Selección de K:** método del codo (inercia/WCSS) y coeficiente de silueta por K.
- **⚙️ Modelos de clustering:**
  - **K-Means**
  - **Jerárquico (Ward)**
- **🧠 PCA:** visualización en 2D y opción 3D (si hay ≥ 3 áreas).
- **🏷️ Perfiles de cluster:** promedios por área, heatmaps, radar chart, boxplots y exportación de resultados.

---

## 🗂️ Archivos principales

- `app.py` → Aplicación de Streamlit (dashboard completo).
- `Clustering_ICFES_Saber11.ipynb` → Notebook de análisis / experimentación.
- `Saber11_Limpio.xlsx` → Dataset de ejemplo (limpio).
- `2do EE_Taller Aprendizaje No Supervisado.pdf` → Guía / taller del proyecto.
- `requirements.txt` → Dependencias para ejecutar el proyecto.

---

## 🚀 Cómo ejecutar el dashboard

### 1) Crear entorno (recomendado)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
```

### 2) Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3) Correr la app
```bash
streamlit run app.py
```

Luego abre el enlace local que te muestra Streamlit en la terminal.

---

## 📂 Datos de entrada

En la barra lateral podrás **cargar un `.xlsx` o `.csv`**.

- Acepta `Saber11_Limpio.xlsx` u otros archivos del taller.
- La app intenta detectar automáticamente columnas de puntaje:
  - Preferentemente columnas tipo `PUNT_*` (excepto `GLOBAL`)
  - O columnas numéricas con keywords como: Matemáticas, Lectura, Ciencias, Sociales, Inglés, etc.

> Si no se detectan columnas de puntaje, revisa los nombres/formatos de tus columnas.

---

## 🧪 Metodología (resumen)

1. **Limpieza/selección** de columnas de puntaje (por área).
2. **Estandarización** con `StandardScaler`.
3. Entrenamiento de:
   - **K-Means** (con evaluación de silueta e inercia)
   - **AgglomerativeClustering (Ward)** (con evaluación de silueta)
4. **PCA** para visualización y comparación.
5. **Caracterización** de clusters (medias, heatmap, radar, boxplots).
6. **Exportación** a CSV con el cluster asignado.

---

## 🧰 Tecnologías

- **Python**
- **Streamlit**
- **Pandas / NumPy**
- **Scikit-learn**
- **Plotly**
- **Matplotlib**
- **SciPy**

---

## 📌 Próximas mejoras (ideas)

- [ ] Guardado/carga de modelos entrenados
- [ ] Soporte para más algoritmos (DBSCAN, GMM, Spectral)
- [ ] Reporte automático en PDF/HTML
- [ ] Pipeline de limpieza configurable (missing values, outliers)

---

## 👤 Autor

Repositorio mantenido por **@Therealdavi836**.

---

## 📝 Nota

Este proyecto es educativo y está orientado a análisis exploratorio y clustering.  
Asegúrate de respetar las políticas de uso y privacidad del dataset si contiene información sensible.
