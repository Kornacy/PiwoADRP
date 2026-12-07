"""Eksperymenty z klasyfikatorem k najbliższych sąsiadów (k-NN).

Uruchomienie z dowolnego katalogu:  python knn/knn.py
Wyniki (tabele CSV i wykresy PNG) trafiają do katalogu knn/wyniki.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

BASE = Path(__file__).resolve().parent
OUT = BASE / "wyniki"
OUT.mkdir(exist_ok=True)
RS = 67  # ten sam podział co dla drzewa decyzyjnego

# ---------------------------------------------------------------- dane
data = pd.read_csv(BASE.parent / "data_clean.csv", encoding="utf-8-sig")
y = data["Style"]
X = pd.get_dummies(data.drop(columns=["Style"]), columns=["BrewMethod"], dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RS, stratify=y
)
print("Zbiór uczący:", X_train.shape, " testowy:", X_test.shape)

SKALERY = {
    "brak": "passthrough",
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
}


def model(k=5, weights="uniform", p=2, skaler="StandardScaler"):
    """Skalowanie jest częścią potoku - skaler uczy się tylko na danych uczących."""
    return Pipeline([("skaler", SKALERY[skaler]),
                     ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights,
                                                  p=p, n_jobs=-1))])


def ocen(m, cechy=None):
    """Uczy model i zwraca słownik metryk (+ czasy uczenia i predykcji)."""
    Xtr = X_train if cechy is None else X_train[cechy]
    Xte = X_test if cechy is None else X_test[cechy]
    t0 = time.perf_counter()
    m.fit(Xtr, y_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = m.predict(Xte)
    t_pred = time.perf_counter() - t0
    return {
        "acc_train": accuracy_score(y_train, m.predict(Xtr)),
        "acc_test": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "t_fit_s": t_fit,
        "t_pred_s": t_pred,
    }


def zapisz(df, nazwa):
    df = df.round(4)
    df.to_csv(OUT / f"{nazwa}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {nazwa} ===")
    print(df.to_string(index=False))
    return df


# ------------------------------------------- E1: skalowanie cech (k = 5)
e1 = zapisz(pd.DataFrame([{"skaler": s, **ocen(model(skaler=s))} for s in SKALERY]),
            "E1_skalowanie")

# ------------------------------------------- E2: liczba sąsiadów i wagi
ks = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 75, 101]
wiersze = []
for w in ["uniform", "distance"]:
    for k in ks:
        wiersze.append({"weights": w, "k": k, **ocen(model(k=k, weights=w))})
e2 = zapisz(pd.DataFrame(wiersze), "E2_k_wagi")
naj = e2.loc[e2["f1_macro"].idxmax()]
best_k, best_w = int(naj["k"]), naj["weights"]
print(f"Najlepsze k = {best_k}, wagi = {best_w}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (w, g) in zip(axes, e2.groupby("weights", sort=False)):
    ax.plot(g["k"], g["acc_train"], "o-", label="Accuracy – zbiór uczący")
    ax.plot(g["k"], g["acc_test"], "s-", label="Accuracy – zbiór testowy")
    ax.plot(g["k"], g["f1_macro"], "^-", label="F1-macro – zbiór testowy")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks], fontsize=8)
    ax.minorticks_off()
    ax.set_title(f"weights = \"{w}\"")
    ax.set_xlabel("Liczba sąsiadów k (skala log.)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Wartość metryki")
axes[0].legend(loc="center right", fontsize=8)
fig.suptitle("Wpływ liczby sąsiadów i sposobu ważenia głosów")
fig.tight_layout()
fig.savefig(OUT / "E2_k_wagi.png", dpi=150)

# ------------------------------------------- E3: metryka odległości
METRYKI = {"Manhattan (p=1)": 1, "Euklidesowa (p=2)": 2, "Minkowskiego p=3": 3}
e3 = zapisz(pd.DataFrame([{"metryka": n, **ocen(model(k=best_k, weights=best_w, p=p))}
                          for n, p in METRYKI.items()]), "E3_metryka")
best_p = METRYKI[e3.loc[e3["f1_macro"].idxmax(), "metryka"]]

# ------------------------------------------- E4: dobór cech
cechy_num = ["OG", "FG", "ABV", "IBU", "Color", "BoilTime", "Efficiency"]
ZESTAWY = {
    "wszystkie (11)": list(X.columns),
    "bez BrewMethod (7)": cechy_num,
    "bez procesowych (5)": ["OG", "FG", "ABV", "IBU", "Color"],
    "IBU, Color, ABV (3)": ["IBU", "Color", "ABV"],
    "IBU, Color, ABV, FG (4)": ["IBU", "Color", "ABV", "FG"],
}
e4 = zapisz(pd.DataFrame([{"cechy": n, **ocen(model(k=best_k, weights=best_w, p=best_p), c)}
                          for n, c in ZESTAWY.items()]), "E4_dobor_cech")
# ------------------------------------------- E5: GridSearchCV (5-fold)
# Zestaw cech też jest parametrem siatki - wybór cech odbywa się w walidacji
# krzyżowej na zbiorze uczącym, a nie na podstawie wyniku testowego z E4.
KANDYDACI = ["bez BrewMethod (7)", "bez procesowych (5)", "IBU, Color, ABV, FG (4)"]


def selektor(nazwa):
    return ColumnTransformer([("sel", "passthrough", ZESTAWY[nazwa])], remainder="drop")


def nazwa_cech(ct):
    return next(n for n in KANDYDACI if ZESTAWY[n] == ct.transformers[0][2])


pipe = Pipeline([("cechy", selektor(KANDYDACI[0])), ("skaler", StandardScaler()),
                 ("knn", KNeighborsClassifier(n_jobs=1))])
param_grid = {
    "cechy": [selektor(n) for n in KANDYDACI],
    "skaler": [StandardScaler(), MinMaxScaler()],
    "knn__n_neighbors": [11, 15, 21, 25, 31, 41],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
gs = GridSearchCV(pipe, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
t0 = time.perf_counter()
gs.fit(X_train, y_train)
t_gs = time.perf_counter() - t0
print(f"\nGridSearchCV: {len(gs.cv_results_['params'])} kombinacji x 5 foldów, czas {t_gs:.1f} s")
print("Najlepsze parametry:", gs.best_params_)
print(f"Najlepszy F1-macro (CV): {gs.best_score_:.4f}")

top = (pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").head(10)
       [["param_cechy", "param_skaler", "param_knn__n_neighbors", "param_knn__weights",
         "param_knn__p", "mean_test_score", "std_test_score"]])
top.columns = ["cechy", "skaler", "k", "weights", "p", "f1_cv_srednia", "f1_cv_odch"]
top["cechy"] = top["cechy"].map(nazwa_cech)
top["skaler"] = top["skaler"].map(lambda s: type(s).__name__)
zapisz(top, "E5_gridsearch_top10")

# ------------------------------------------- Model końcowy
best = gs.best_estimator_
wynik = ocen(best)
bp = {k.replace("knn__", ""): v for k, v in gs.best_params_.items()}
bp["skaler"] = type(bp["skaler"]).__name__
bp["cechy"] = nazwa_cech(bp["cechy"])
zapisz(pd.DataFrame([{**bp, **wynik, "f1_cv": gs.best_score_,
                      "t_gridsearch_s": t_gs}]), "model_koncowy")

y_pred = best.predict(X_test)
raport = classification_report(y_test, y_pred, output_dict=True)
zapisz(pd.DataFrame(raport).T.drop(index=["accuracy"]).reset_index()
       .rename(columns={"index": "klasa"}), "raport_klasyfikacji")

klasy = y.value_counts().index
cm = confusion_matrix(y_test, y_pred, labels=klasy, normalize="true")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", xticklabels=klasy,
            yticklabels=klasy, ax=ax, cbar_kws={"label": "Odsetek klasy rzeczywistej"})
ax.set_xlabel("Klasa przewidziana")
ax.set_ylabel("Klasa rzeczywista")
ax.set_title("Znormalizowana macierz pomyłek – k-NN (model końcowy)")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(OUT / "macierz_pomylek.png", dpi=150)

print("\nZapisano wyniki w:", OUT)
