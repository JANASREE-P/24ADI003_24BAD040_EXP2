print("JANASREE P 24BAD040")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("C:\\Users\\janas\\Downloads\\bottle.csv", low_memory=False)

possible_cols = df.columns.str.lower()

lat = [c for c in df.columns if 'lat' in c.lower()]
lon = [c for c in df.columns if 'lon' in c.lower()]

features = ['Depthm', 'Salnty', 'O2ml_L']
if lat: features.append(lat[0])
if lon: features.append(lon[0])

target = 'T_degC'

data = df[features + [target]].fillna(df.mean(numeric_only=True))

X = StandardScaler().fit_transform(data[features])
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

y_pred = LinearRegression().fit(X_train, y_train).predict(X_test)

print(mean_squared_error(y_test, y_pred))
print(np.sqrt(mean_squared_error(y_test, y_pred)))
print(r2_score(y_test, y_pred))

plt.scatter(y_test, y_pred)
plt.show()

plt.scatter(y_pred, y_test - y_pred)
plt.axhline(0)
plt.show()

print(r2_score(y_test, Ridge().fit(X_train, y_train).predict(X_test)))
print(r2_score(y_test, Lasso(alpha=0.01).fit(X_train, y_train).predict(X_test)))
