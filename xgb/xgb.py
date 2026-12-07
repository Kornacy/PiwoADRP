"""Eksperymenty z gradientowym wzmacnianiem drzew (XGBClassifier, biblioteka XGBoost).

Uruchomienie z dowolnego katalogu:  python xgb/xgb.py
Wyniki (tabele CSV i wykresy PNG) trafiają do katalogu xgb/wyniki.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
OUT = BASE / "wyniki"
OUT.mkdir(exist_ok=True)
RS = 67  # ten sam podział co dla pozostałych metod

# ---------------------------------------------------------------- dane
data = pd.read_csv(BASE.parent / "data_clean.csv", encoding="utf-8-sig")
y = data["Style"]
X = pd.get_dummies(data.drop(columns=["Style"]), columns=["BrewMethod"], dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RS, stratify=y
)
# XGBoost wymaga etykiet w postaci liczb 0..K-1
le = LabelEncoder().fit(y)
yk_train, yk_test = le.transform(y_train), le.transform(y_test)
print("Zbiór uczący:", X_train.shape, " testowy:", X_test.shape)


def xgb(**kw):
    p = dict(n_estimators=300, learning_rate=0.1, max_depth=6,
             tree_method="hist", random_state=RS, n_jobs=-1)
    p.update(kw)
    return XGBClassifier(**p)


def ocen(model):
    """Uczy model i zwraca słownik metryk (+ czasy uczenia i predykcji)."""
    t0 = time.perf_counter()
    model.fit(X_train, yk_train)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    t_pred = time.perf_counter() - t0
    return {
        "acc_train": accuracy_score(yk_train, model.predict(X_train)),
        "acc_test": accuracy_score(yk_test, y_pred),
        "f1_macro": f1_score(yk_test, y_pred, average="macro"),
        "t_fit_s": t_fit,
        "t_pred_s": t_pred,
    }


def zapisz(df, nazwa):
    df = df.round(4)
    df.to_csv(OUT / f"{nazwa}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {nazwa} ===")
    print(df.to_string(index=False))
    return df


# ------------------------------------------- E1: liczba drzew i współczynnik uczenia
drzewa = [25, 50, 100, 200, 400, 800]
wiersze = []
for lr in [0.03, 0.1, 0.3]:
    for n in drzewa:
        wiersze.append({"learning_rate": lr, "n_estimators": n,
                        **ocen(xgb(n_estimators=n, learning_rate=lr))})
e1 = zapisz(pd.DataFrame(wiersze), "E1_drzewa_learning_rate")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for lr, g in e1.groupby("learning_rate"):
    axes[0].plot(g["n_estimators"], g["f1_macro"], "o-", label=f"learning_rate = {lr}")
    axes[1].plot(g["n_estimators"], g["acc_train"], "o-", label=f"learning_rate = {lr}")
for ax, tyt in zip(axes, ["F1-macro – zbiór testowy", "Accuracy – zbiór uczący"]):
    ax.set_xscale("log")
    ax.set_xticks(drzewa, [str(n) for n in drzewa])
    ax.minorticks_off()
    ax.set_xlabel("Liczba drzew (skala log.)")
    ax.set_title(tyt)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Wpływ liczby drzew i współczynnika uczenia (XGBoost)")
fig.tight_layout()
fig.savefig(OUT / "E1_drzewa_learning_rate.png", dpi=150)

# ------------------------------------------- E2: głębokość drzew
e2 = zapisz(pd.DataFrame([{"max_depth": d, **ocen(xgb(max_depth=d))}
                          for d in [2, 3, 4, 6, 8, 10]]), "E2_max_depth")

# ------------------------------------------- E3: losowanie rekordów i cech
wiersze = []
for ss in [0.6, 0.8, 1.0]:
    for cs in [0.6, 0.8, 1.0]:
        wiersze.append({"subsample": ss, "colsample_bytree": cs,
                        **ocen(xgb(subsample=ss, colsample_bytree=cs))})
e3 = zapisz(pd.DataFrame(wiersze), "E3_subsample")

# ------------------------------------------- E4: GridSearchCV (5-fold)
# Zakres siatki wynika z eksperymentów 1–3: płytkie drzewa, 100–400 drzew
# przy learning_rate = 0,1 oraz losowanie części cech (colsample_bytree).
param_grid = {
    "n_estimators": [100, 200, 400],
    "max_depth": [2, 3, 4, 6],
    "colsample_bytree": [0.6, 1.0],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
gs = GridSearchCV(xgb(n_jobs=2), param_grid, scoring="f1_macro", cv=cv, n_jobs=8)
t0 = time.perf_counter()
gs.fit(X_train, yk_train)
t_gs = time.perf_counter() - t0
print(f"\nGridSearchCV: {len(gs.cv_results_['params'])} kombinacji x 5 foldów, czas {t_gs:.1f} s")
print("Najlepsze parametry:", gs.best_params_)
print(f"Najlepszy F1-macro (CV): {gs.best_score_:.4f}")

top = (pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").head(10)
       [["param_n_estimators", "param_max_depth", "param_colsample_bytree",
         "mean_test_score", "std_test_score", "mean_fit_time"]])
top.columns = ["n_estimators", "max_depth", "colsample_bytree",
               "f1_cv_srednia", "f1_cv_odch", "t_fit_s"]
zapisz(top, "E4_gridsearch_top10")

# ------------------------------------------- Model końcowy
best = gs.best_estimator_.set_params(n_jobs=-1)
wynik = ocen(best)
zapisz(pd.DataFrame([{"learning_rate": 0.1, **gs.best_params_, **wynik,
                      "f1_cv": gs.best_score_, "t_gridsearch_s": t_gs}]), "model_koncowy")

y_pred = le.inverse_transform(best.predict(X_test))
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
ax.set_title("Znormalizowana macierz pomyłek – XGBoost (model końcowy)")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(OUT / "macierz_pomylek.png", dpi=150)

print("\nZapisano wyniki w:", OUT)
