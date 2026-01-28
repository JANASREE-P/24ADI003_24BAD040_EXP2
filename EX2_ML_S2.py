print("JANASREE 24BAD040")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve

df = pd.read_csv("C:\\Users\\janas\\Downloads\\LIC.csv")

cols = {c.lower(): c for c in df.columns}

open_c = cols[[c for c in cols if 'open' in c][0]]
high_c = cols[[c for c in cols if 'high' in c][0]]
low_c  = cols[[c for c in cols if 'low' in c][0]]
close_c = cols[[c for c in cols if 'close' in c][0]]
vol_c = cols[[c for c in cols if 'vol' in c][0]]

df['Price_Movement'] = (df[close_c] > df[open_c]).astype(int)

features = [open_c, high_c, low_c, vol_c]
data = df[features + ['Price_Movement']].fillna(df.mean(numeric_only=True))

X = StandardScaler().fit_transform(data[features])
y = data['Price_Movement']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(solver='liblinear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print(accuracy_score(y_test, y_pred))
print(precision_score(y_test, y_pred))
print(recall_score(y_test, y_pred))
print(f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr)
plt.show()

plt.bar(features, model.coef_[0])
plt.show()
