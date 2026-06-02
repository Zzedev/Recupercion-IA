import pandas as pd
import joblib
import os
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar datos
print("Cargando la info..")
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# Unir y limpiar
df = X.copy()
df['target'] = y
df = df.dropna()
print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

# Separar X y y
X = df.drop('target', axis=1)
y = df['target']

# Dividir
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Escalar
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Crear carpeta
os.makedirs('models', exist_ok=True)

# Guardar scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("Scaler guardado")

# Entrenar MLP
print("Entrenando modelo...")
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True
)
mlp.fit(X_train_scaled, y_train)
print("Entrenamiento finalizado")

# Guardar modelo
joblib.dump(mlp, 'models/mlp_heart_model.pkl')
print("Modelo guardado")

# Verificar archivos
size_model = os.path.getsize('models/mlp_heart_model.pkl') / 1024
size_scaler = os.path.getsize('models/scaler.pkl') / 1024
print(f"mlp_heart_model.pkl: {size_model:.2f} KB")
print(f"scaler.pkl: {size_scaler:.2f} KB")

# Probar que se puede cargar
print("\nProbando carga del modelo...")
test_load = joblib.load('models/mlp_heart_model.pkl')
print("Modelo cargado.")

# Prediccione
y_pred = mlp.predict(X_test_scaled)
y_proba = mlp.predict_proba(X_test_scaled)[:, 1]

# Métricas
print("\n=== MÉTRICAS ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")

# Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
print(f"AUC: {roc_auc:.4f}")
