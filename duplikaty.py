"""Wyjaśnienie dokładności 99,99% na zbiorze uczącym (k-NN z k = 1 lub wagami
odległościowymi oraz drzewo bez ograniczeń).

Uruchomienie:  python duplikaty.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
RS = 67

data = pd.read_csv(BASE / "data_clean.csv", encoding="utf-8-sig")
y = data["Style"]
X = pd.get_dummies(data.drop(columns=["Style"]), columns=["BrewMethod"], dtype=int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RS, stratify=y)

# rekordy uczące o identycznych wartościach wszystkich cech, ale różnych stylach
uczace = X_train.assign(Style=y_train.values)
grupy = uczace.groupby(list(X_train.columns))["Style"].agg(["size", "nunique"])
sprzeczne = grupy[grupy["nunique"] > 1]
print("Grupy identycznych rekordów z różnymi stylami:", len(sprzeczne))
print("Liczba takich rekordów:", int(sprzeczne["size"].sum()))

modele = {
    "k-NN, k = 1": Pipeline([("skaler", StandardScaler()),
                             ("knn", KNeighborsClassifier(n_neighbors=1))]),
    "k-NN, k = 15, wagi odległościowe": Pipeline([
        ("skaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=15, weights="distance"))]),
    "Drzewo bez ograniczeń": DecisionTreeClassifier(random_state=RS),
}
for nazwa, m in modele.items():
    m.fit(X_train, y_train)
    bledy = int((m.predict(X_train) != y_train).sum())
    print(f"{nazwa}: błędy na zbiorze uczącym {bledy} z {len(y_train)}, "
          f"dokładność {1 - bledy / len(y_train):.4%}")
