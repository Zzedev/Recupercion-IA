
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