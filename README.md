# Heart Disease MLP

Este proyecto usa inteligencia artificial para predecir si una persona tiene enfermedad cardíaca basándose en sus datos médicos (utilizando diferentes variables como referencia edad, presión arterial, colesterol, etc.).

## Instalación

pip install -r requirements.txt

## Orden de ejecucion para que funcione:

### 1. Instalar requerimientos (solo una vez)
pip install -r requirements.txt

#### 2. Análisis de datos
python heart_disease_eda.py

#### 3. Entrenar modelo
python mlp_training.py

#### 4. Hacer predicciones
python mlp_inference.py

## Como se carga la informacion , a travez del sitio
https://archive.ics.uci.edu/dataset/45/heart+disease


 Esta informacion se carga por medio de una libreria existente que aloja la base de datos. no fue necesario utilizar el csv.

 

### El archivo heart.py demuestra como importar la informacion de la


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from ucimlrepo import fetch_ucirepo

# fetch dataset
heart_disease = fetch_ucirepo(id=45)

# data (en pandas dataframes)
X = heart_disease.data.features
y = heart_disease.data.targets

data = pd.concat([X, y], axis=1)
data.head()

data.info()
     
data.describe()

 ## Estructura del proyecto

| Archivo | Qué hace |
|---------|----------|
| `heart_disease_eda.py` | Analiza los datos y hace gráficos |
| `mlp_training.py` | Entrena la red neuronal |
| `mlp_inference.py` | Usa el modelo para predecir |
| `requirements.txt` | Paquetes necesarios |
| `models/` | Carpeta donde se guarda el modelo |