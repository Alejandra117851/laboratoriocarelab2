# Ma. Alejandra & Shaira Care Lab

Aplicacion web construida con Flask para analizar el dataset clinico **DEMALE-HSJM 2025**. Ofrece una experiencia guiada para personal no tecnico: valida rangos reales, identifica claramente si la prediccion corresponde a **dengue, malaria o leptospirosis** y muestra metricas explicables.

## Que puedes hacer
- Cargar archivos `.csv`, `.xlsx` o `.xls` con todas las columnas predictoras y la columna objetivo `diagnosis`. La app valida automaticamente valores fuera de rango y reporta los primeros registros con la prediccion y el nombre de la enfermedad.
- Realizar predicciones individuales con un formulario autogenerado que indica el tipo de dato (0/1, entero o decimal) y el rango observado para cada variable.
- Revisar metricas de referencia, matriz de confusion (tabla + imagen) y distribuciones de clases antes y despues del balanceo.
- Entrenar de nuevo los modelos (regresion logistica y red neuronal MLP) ejecutando un unico script.

## Tecnologias
- **Backend:** Flask, pandas, scikit-learn, imbalanced-learn (RandomOverSampler para balancear).
- **Frontend:** HTML/CSS vanilla + JavaScript modular que construye los formularios y paneles a partir de `metrics.json`.
- **Persistencia de modelos:** `joblib` + un archivo `metrics.json` que almacena el orden de las variables, metricas y restricciones por campo.

## Puesta en marcha
1. (Opcional) Crear y activar un entorno virtual.
2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Entrenar y guardar los modelos (solo la primera vez o cuando cambie el dataset):
   ```bash
   python train_models.py            # usa DEMALE por defecto
   # opcional: python train_models.py --dataset covid_hiv
   ```
   Durante el entrenamiento se generara `models/metrics.json`, los pipelines `.joblib` y las restricciones de cada variable.
4. Iniciar el servidor Flask:
   ```bash
   python app.py
   ```
5. Abrir `http://127.0.0.1:5000` en el navegador.

## Columnas requeridas (prediccion por lotes)
El archivo debe incluir todas las columnas predictoras mas la columna objetivo `diagnosis`:
```
male, female, age, urban_origin, rural_origin, homemaker, student, professional,
merchant, agriculture_livestock, various_jobs, unemployed, hospitalization_days,
body_temperature, fever, headache, dizziness, loss_of_appetite, weakness, myalgias,
arthralgias, eye_pain, hemorrhages, vomiting, abdominal_pain, chills, hemoptysis,
edema, jaundice, bruises, petechiae, rash, diarrhea, respiratory_difficulty, itching,
hematocrit, hemoglobin, red_blood_cells, white_blood_cells, neutrophils, eosinophils,
basophils, monocytes, lymphocytes, platelets, AST (SGOT), ALT (SGPT),
ALP (alkaline_phosphatase), total_bilirubin, direct_bilirubin, indirect_bilirubin,
total_proteins, albumin, creatinine, urea, diagnosis
```
La interfaz indica dinamicamente si el campo es binario (0/1), entero o decimal y el rango observado durante el entrenamiento.

## Endpoints principales
- `GET /api/status`: devuelve orden de variables, metadata de los campos, modelos disponibles, clases, balance del dataset y metricas de referencia.
- `POST /api/predict/individual`: recibe JSON `{ "model": "...", "features": { ... } }` y responde con la clase predicha (nombre + id) y las probabilidades por enfermedad.
- `POST /api/predict/batch`: procesa un archivo cargado via formulario, valida rangos, calcula metricas, matriz de confusion (tabla + PNG base64) y entrega los primeros registros con `prediction` y `prediction_label`.

## Notas
- Si modificas el dataset o los hiperparametros, vuelve a ejecutar `python train_models.py` para regenerar los artefactos.
- El frontend siempre se adapta a la informacion que encuentre en `models/metrics.json`, por lo que los formularios y textos se actualizan automaticamente tras cada reentrenamiento.
