import joblib
import numpy as np
import matplotlib.pyplot as plt

# Cargar modelo y scaler
print("Cargando modelo...")
modelo = joblib.load('models/mlp_heart_model.pkl')
scaler = joblib.load('models/scaler.pkl')
print("Modelo cargado!")

# Ver parámetros del modelo
print("\nParámetros del modelo:")
print(modelo.get_params())

# 3 pacientes de ejemplo (valores inventados)
# Paciente 1: joven, sano probable
# Paciente 2: mayor, enfermo probable
# Paciente 3: intermedio
pacientes = [
    [45, 1, 2, 120, 200, 0, 1, 160, 0, 1.2, 2, 0, 3],   # paciente 1
    [65, 1, 4, 150, 280, 1, 2, 140, 1, 2.5, 3, 2, 7],   # paciente 2
    [55, 0, 3, 130, 240, 0, 1, 155, 0, 1.8, 2, 1, 6]    # paciente 3
]

nombres = ["Paciente 1", "Paciente 2", "Paciente 3"]

# Es
pacientes_scaled = scaler.transform(pacientes)

# buscamos las predicciones
predicciones = modelo.predict(pacientes_scaled)
probabilidades = modelo.predict_proba(pacientes_scaled)

# resultados de la IA
print("\n=== RESULTADOS ===")
print("-" * 60)
for i in range(len(pacientes)):
    if predicciones[i] == 0:
        estado = "SANO"
        confianza = probabilidades[i][0] * 100
    else:
        estado = "ENFERMO"
        confianza = probabilidades[i][1] * 100
    print(f"{nombres[i]}: {estado} con {confianza:.1f}% de confianza")
print("-" * 60)

# Gráfica de barras horizontale
plt.figure(figsize=(8, 5))
y_pos = np.arange(len(nombres))
plt.barh(y_pos - 0.2, probabilidades[:, 0], height=0.4, label='Sano', color='green')
plt.barh(y_pos + 0.2, probabilidades[:, 1], height=0.4, label='Enfermedad', color='red')
plt.yticks(y_pos, nombres)
plt.xlabel("Probabilidad")
plt.title("Probabilidad por paciente")
plt.legend()
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()