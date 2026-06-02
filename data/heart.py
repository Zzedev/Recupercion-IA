
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from ucimlrepo import fetch_ucirepo

# fetch dataset
heart_disease = fetch_ucirepo(id=45)

# data (as pandas dataframes)
X = heart_disease.data.features
y = heart_disease.data.targets

data = pd.concat([X, y], axis=1)
data.head()

data.info()
     
data.describe()

print("Number of missing values in each column:")
print(data.isnull().sum())
# Pruebas de carga y representacion de graficas
plt.title('Distribution of Target Variable')
plt.xlabel('Heart Disease Presence (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.show()