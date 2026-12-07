"""Eksperymenty z lasem losowym (RandomForestClassifier).

Uruchomienie z dowolnego katalogu:  python las/las.py
Wyniki (tabele CSV i wykresy PNG) trafiają do katalogu las/wyniki.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)

BASE = Path(__file__).resolve().parent
OUT = BASE / "wyniki"
OUT.mkdir(exist_ok=True)
RS = 67  # ten sam podział co dla k-NN i drzewa decyzyjnego

# ---------------------------------------------------------------- dane
data = pd.read_csv(BASE.parent / "data_clean.csv", encoding="utf-8-sig")
y = data["Style"]
X = pd.get_dummies(data.drop(columns=["Style"]), columns=["BrewMethod"], dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RS, stratify=y
)
print("Zbiór uczący:", X_train.shape, " testowy:", X_test.shape)
# Las, tak jak pojedyncze drzewo, nie wymaga skalowania cech.


def ocen(model):
    """Uczy model i zwraca słownik metryk (+ czasy uczenia i predykcji)."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    t_pred = time.perf_counter() - t0
    return {
        "acc_train": accuracy_score(y_train, model.predict(X_train)),
        "acc_test": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "t_fit_s": t_fit,
        "t_pred_s": t_pred,
    }


def las(**kw):
    kw.setdefault("n_estimators", 200)
    return RandomForestClassifier(random_state=RS, n_jobs=-1, **kw)


def zapisz(df, nazwa):
    df = df.round(4)
    df.to_csv(OUT / f"{nazwa}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {nazwa} ===")
    print(df.to_string(index=False))
    return df


# ------------------------------------------- E1: liczba drzew
drzewa = [1, 5, 10, 25, 50, 100, 200, 400]
e1 = zapisz(pd.DataFrame([{"n_estimators": n, **ocen(las(n_estimators=n))}
                          for n in drzewa]), "E1_liczba_drzew")

fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.plot(e1["n_estimators"], e1["acc_test"], "s-", label="Accuracy – zbiór testowy")
ax1.plot(e1["n_estimators"], e1["f1_macro"], "^-", label="F1-macro – zbiór testowy")
ax1.set_xscale("log")
ax1.set_xticks(drzewa, [str(n) for n in drzewa])
ax1.minorticks_off()
ax1.set_xlabel("Liczba drzew (skala log.)")
ax1.set_ylabel("Wartość metryki")
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
ax2.plot(e1["n_estimators"], e1["t_fit_s"], "o--", color="grey", label="Czas uczenia [s]")
ax2.set_ylabel("Czas uczenia [s]")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
ax1.set_title("Wpływ liczby drzew na jakość i czas uczenia lasu losowego")
fig.tight_layout()
fig.savefig(OUT / "E1_liczba_drzew.png", dpi=150)

# ------------------------------------------- E2: min. liczba próbek w liściu
e2 = zapisz(pd.DataFrame([{"min_samples_leaf": m, **ocen(las(min_samples_leaf=m))}
                          for m in [1, 2, 5, 10, 20, 50]]), "E2_min_samples_leaf")

# ------------------------------------------- E3: liczba cech losowanych w węźle
# max_features = 11 oznacza wszystkie cechy, czyli zwykły bagging drzew.
e3 = zapisz(pd.DataFrame([{"max_features": m, **ocen(las(max_features=m))}
                          for m in [1, 2, 3, 5, 7, 11]]), "E3_max_features")

# ------------------------------------------- E4: GridSearchCV (5-fold)
param_grid = {
    "max_depth": [15, 25, None],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_features": [2, 3, 5],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
gs = GridSearchCV(RandomForestClassifier(n_estimators=200, random_state=RS, n_jobs=1),
                  param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
t0 = time.perf_counter()
gs.fit(X_train, y_train)
t_gs = time.perf_counter() - t0
print(f"\nGridSearchCV: {len(gs.cv_results_['params'])} kombinacji x 5 foldów, czas {t_gs:.1f} s")
print("Najlepsze parametry:", gs.best_params_)
print(f"Najlepszy F1-macro (CV): {gs.best_score_:.4f}")

top = (pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").head(10)
       [["param_max_depth", "param_min_samples_leaf", "param_max_features",
         "mean_test_score", "std_test_score", "mean_fit_time"]])
top.columns = ["max_depth", "min_samples_leaf", "max_features",
               "f1_cv_srednia", "f1_cv_odch", "t_fit_s"]
zapisz(top.astype({"max_depth": object}).fillna("brak"), "E4_gridsearch_top10")

# ------------------------------------------- Model końcowy
best = gs.best_estimator_.set_params(n_jobs=-1)
wynik = ocen(best)
zapisz(pd.DataFrame([{"n_estimators": 200, **gs.best_params_, **wynik,
                      "f1_cv": gs.best_score_, "t_gridsearch_s": t_gs}])
       .astype({"max_depth": object}).fillna("brak"), "model_koncowy")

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
ax.set_title("Znormalizowana macierz pomyłek – las losowy (model końcowy)")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(OUT / "macierz_pomylek.png", dpi=150)

waznosc = (pd.Series(best.feature_importances_, index=X.columns)
           .sort_values(ascending=False))
zapisz(waznosc.rename("waznosc").rename_axis("cecha").reset_index(), "waznosc_cech")
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.barplot(x=waznosc.values, y=waznosc.index, color="#2c5f2d", ax=ax)
ax.set_xlabel("Ważność cechy (średni spadek nieczystości)")
ax.set_ylabel("")
ax.set_title("Ważność cech – las losowy")
fig.tight_layout()
fig.savefig(OUT / "waznosc_cech.png", dpi=150)

print("\nZapisano wyniki w:", OUT)
