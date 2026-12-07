"""Porównanie modeli końcowych wszystkich czterech metod.

Uruchomienie (po skryptach knn, drzewo, las i xgb):  python porownanie.py
Parametry modeli końcowych są odczytywane z plików */wyniki/model_koncowy.csv.
Wyniki trafiają do katalogu porownanie_wyniki.
"""
import time
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
OUT = BASE / "porownanie_wyniki"
OUT.mkdir(exist_ok=True)
RS = 67

data = pd.read_csv(BASE / "data_clean.csv", encoding="utf-8-sig")
le = LabelEncoder().fit(data["Style"])
y = pd.Series(le.transform(data["Style"]))  # liczby 0..11 – wymagane przez XGBoost
X = pd.get_dummies(data.drop(columns=["Style"]), columns=["BrewMethod"], dtype=int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RS, stratify=y)


def wczytaj(folder):
    return pd.read_csv(BASE / folder / "wyniki" / "model_koncowy.csv",
                       encoding="utf-8-sig").iloc[0]


def brak(v):
    return None if str(v) == "brak" else int(float(v))


# ---------------------------------------------- modele końcowe
k = wczytaj("knn")
CECHY = {"IBU, Color, ABV, FG (4)": ["IBU", "Color", "ABV", "FG"],
         "bez procesowych (5)": ["OG", "FG", "ABV", "IBU", "Color"],
         "bez BrewMethod (7)": ["OG", "FG", "ABV", "IBU", "Color", "BoilTime", "Efficiency"]}
knn = Pipeline([
    ("cechy", ColumnTransformer([("sel", "passthrough", CECHY[k["cechy"]])], remainder="drop")),
    ("skaler", {"MinMaxScaler": MinMaxScaler(), "StandardScaler": StandardScaler()}[k["skaler"]]),
    ("knn", KNeighborsClassifier(n_neighbors=int(k["n_neighbors"]), weights=k["weights"],
                                 p=int(k["p"]), n_jobs=-1))])

d = wczytaj("drzewo")
drzewo = DecisionTreeClassifier(criterion=d["criterion"], max_depth=brak(d["max_depth"]),
                                min_samples_leaf=int(d["min_samples_leaf"]),
                                class_weight=None if d["class_weight"] == "brak" else d["class_weight"],
                                random_state=RS)

r = wczytaj("las")
las = RandomForestClassifier(n_estimators=int(r["n_estimators"]), max_depth=brak(r["max_depth"]),
                             min_samples_leaf=int(r["min_samples_leaf"]),
                             max_features=int(r["max_features"]), random_state=RS, n_jobs=-1)

g = wczytaj("xgb")
xgb = XGBClassifier(n_estimators=int(g["n_estimators"]), learning_rate=float(g["learning_rate"]),
                    max_depth=int(g["max_depth"]), colsample_bytree=float(g["colsample_bytree"]),
                    tree_method="hist",
                    random_state=RS, n_jobs=-1)

MODELE = {
    "Klasa dominująca (punkt odniesienia)": DummyClassifier(strategy="most_frequent"),
    "k-NN": knn,
    "Drzewo decyzyjne": drzewo,
    "Las losowy": las,
    "XGBoost": xgb,
}
F1_CV = {"k-NN": k["f1_cv"], "Drzewo decyzyjne": d["f1_cv"],
         "Las losowy": r["f1_cv"], "XGBoost": g["f1_cv"]}

# ---------------------------------------------- ocena na zbiorze testowym
wiersze, pred = [], {}
for nazwa, m in MODELE.items():
    t0 = time.perf_counter()
    m.fit(X_train, y_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = m.predict(X_test)
    t_pred = time.perf_counter() - t0
    pred[nazwa] = p
    wiersze.append({"metoda": nazwa,
                    "acc_train": accuracy_score(y_train, m.predict(X_train)),
                    "acc_test": accuracy_score(y_test, p),
                    "f1_macro": f1_score(y_test, p, average="macro"),
                    "f1_cv_gridsearch": F1_CV.get(nazwa, float("nan")),
                    "t_fit_s": t_fit, "t_pred_s": t_pred})
tab = pd.DataFrame(wiersze).round(4)
tab.to_csv(OUT / "porownanie_test.csv", index=False, encoding="utf-8-sig")
print("=== Zbiór testowy ===\n", tab.to_string(index=False))

# ---------------------------------------------- test McNemara (pary metod)
poprawne = {n: (p == y_test.values) for n, p in pred.items() if n in F1_CV}
wiersze = []
for a, b in combinations(poprawne, 2):
    tylko_a = int((poprawne[a] & ~poprawne[b]).sum())
    tylko_b = int((~poprawne[a] & poprawne[b]).sum())
    wiersze.append({"metoda_A": a, "metoda_B": b, "tylko_A_dobrze": tylko_a,
                    "tylko_B_dobrze": tylko_b,
                    "p_value": binomtest(tylko_a, tylko_a + tylko_b).pvalue})
mc = pd.DataFrame(wiersze).round(4)
mc.to_csv(OUT / "mcnemar.csv", index=False, encoding="utf-8-sig")
print("\n=== Test McNemara (dokładny) ===\n", mc.to_string(index=False))

# ---------------------------------------------- 5-krotna CV na całym zbiorze
# Parametry są już ustalone, więc CV na całym zbiorze ocenia stabilność wyniku
# na innych podziałach danych niż ten użyty w eksperymentach.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
wiersze = []
for nazwa, m in MODELE.items():
    s = cross_val_score(m, X, y, cv=cv, scoring="f1_macro")
    wiersze.append({"metoda": nazwa, **{f"fold{i + 1}": v for i, v in enumerate(s)},
                    "srednia": s.mean(), "odch": s.std()})
cvt = pd.DataFrame(wiersze).round(4)
cvt.to_csv(OUT / "cv_caly_zbior.csv", index=False, encoding="utf-8-sig")
print("\n=== F1-macro, 5-krotna CV na całym zbiorze ===\n", cvt.to_string(index=False))

# ---------------------------------------------- F1 dla poszczególnych stylów
# Odczyt raportów klasyfikacji zapisanych przez skrypty poszczególnych metod.
f1_klas = pd.DataFrame({
    nazwa: pd.read_csv(BASE / folder / "wyniki" / "raport_klasyfikacji.csv",
                       encoding="utf-8-sig").set_index("klasa")["f1-score"]
    for nazwa, folder in [("k-NN", "knn"), ("Drzewo decyzyjne", "drzewo"),
                          ("Las losowy", "las"), ("XGBoost", "xgb")]})
f1_klas = f1_klas.loc[list(data["Style"].value_counts().index) + ["macro avg"]].round(4)
f1_klas.to_csv(OUT / "f1_style.csv", encoding="utf-8-sig")
print("\n=== F1 dla poszczególnych stylów ===\n", f1_klas.to_string())
