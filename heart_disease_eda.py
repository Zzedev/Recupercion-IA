import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo

# Cargar datos desde la libreria UCI ML Repo
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# Unir features y target en un solo DF
df = X.copy()
df['target'] = y

#impresion de las filas
print("Primeras 5 filas:")
print(df.head())
print("\nDimensiones:", df.shape)
print("\nTipos de datos:")
print(df.dtypes)
print("\nValores nulos:")
print(df.isnull().sum())
print("\nEstadísticas descriptivas:")
print(df.describe())

# imprimimos las catgorias
print("\nDistribución de target:")
print(df['target'].value_counts())
df['target'].value_counts().plot(kind='bar', color=['blue', 'orange'])
plt.title("Distribución de clases (0=sano, 1=enfermedad)")
plt.xlabel("Clase")
plt.ylabel("Cantidad")
plt.show()

porcentaje = df['target'].value_counts(normalize=True) * 100
print(f"Clase 0: {porcentaje[0]:.1f}%")
print(f"Clase 1: {porcentaje[1]:.1f}%")

# Gráfica 1: histograma
df[['age','trestbps','chol','thalach','oldpeak']].hist(figsize=(12, 8), bins=20)
plt.suptitle("Histogramas de variables numéricas")
plt.show()

# Gráfica 2: countplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
sns.countplot(x='sex', data=df, ax=axes[0,0])
sns.countplot(x='cp', data=df, ax=axes[0,1])
sns.countplot(x='fbs', data=df, ax=axes[0,2])
sns.countplot(x='restecg', data=df, ax=axes[1,0])
sns.countplot(x='exang', data=df, ax=axes[1,1])
sns.countplot(x='slope', data=df, ax=axes[1,2])
plt.tight_layout()
plt.show()

# Gráfica: boxplots 
fig, axes = plt.subplots(1, 5, figsize=(20, 5))
for i, col in enumerate(['age','trestbps','chol','thalach','oldpeak']):
    sns.boxplot(x='target', y=col, data=df, ax=axes[i])
    axes[i].set_title(f'{col} vs target')
plt.tight_layout()
plt.show()

# Gráfica: mapa de correlación
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Mapa de correlación de Pearson")
plt.show()

# Gráfica: pairplot
sns.pairplot(df[['age','thalach','oldpeak','chol','target']], hue='target')
plt.show()

# Gráfica 6: correlación con target
corr_target = df.corr()['target'].sort_values(ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x=corr_target.values, y=corr_target.index, palette='viridis')
plt.title("Correlación de cada variable con target")
plt.xlabel("Correlación")
plt.show()