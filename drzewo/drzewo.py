"""Eksperymenty z klasyfikatorem drzewa decyzyjnego (DecisionTreeClassifier).

Uruchomienie z dowolnego katalogu:  python drzewo/drzewo.py
Wyniki (tabele CSV i wykresy PNG) trafiają do katalogu drzewo/wyniki.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE = Path(__file__).resolve().parent
OUT = BASE / "wyniki"
OUT.mkdir(exist_ok=True)
RS = 67  # ten sam podział co w k-NN, aby wyniki były porównywalne

# ---------------------------------------------------------------- dane
data = pd.read_csv(BASE.parent / "data_clean.csv", encoding="utf-8-sig")
y = data["Style"]
X = pd.get_dummies(data.drop(columns=["Style"]), columns=["BrewMethod"], dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RS, stratify=y
)
print("Zbiór uczący:", X_train.shape, " testowy:", X_test.shape)
# Drzewa nie wymagają skalowania cech - podział w węźle zależy tylko od
# porządku wartości, więc standaryzacja nie zmienia wyniku.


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
        "glebokosc": model.get_depth(),
        "liscie": model.get_n_leaves(),
        "t_fit_s": t_fit,
        "t_pred_s": t_pred,
    }


def zapisz(df, nazwa):
    df = df.round(4)
    df.to_csv(OUT / f"{nazwa}.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== {nazwa} ===")
    print(df.to_string(index=False))
    return df


# ------------------------------------------- E1: drzewo bez ograniczeń
e1 = zapisz(pd.DataFrame([ocen(DecisionTreeClassifier(random_state=RS))]),
            "E1_drzewo_bazowe")

# ------------------------------------------- E2: maksymalna głębokość
glebokosci = [2, 4, 6, 8, 10, 12, 14, 16, 20, 25, None]
wiersze = []
for d in glebokosci:
    r = ocen(DecisionTreeClassifier(max_depth=d, random_state=RS))
    wiersze.append({"max_depth": "brak" if d is None else d, **r})
e2 = zapisz(pd.DataFrame(wiersze), "E2_max_depth")
best_depth = int(e2.loc[e2["f1_macro"].idxmax(), "glebokosc"])
print("Najlepsza głębokość wg F1-macro:", best_depth)

fig, ax = plt.subplots(figsize=(9, 4.5))
xs = e2["glebokosc"]
ax.plot(xs, e2["acc_train"], "o-", label="Accuracy – zbiór uczący")
ax.plot(xs, e2["acc_test"], "s-", label="Accuracy – zbiór testowy")
ax.plot(xs, e2["f1_macro"], "^-", label="F1-macro – zbiór testowy")
ax.axvline(best_depth, color="grey", ls="--", lw=1)
ax.set_xlabel("Rzeczywista głębokość drzewa")
ax.set_ylabel("Wartość metryki")
ax.set_title("Wpływ maksymalnej głębokości drzewa na jakość klasyfikacji")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "E2_max_depth.png", dpi=150)

# ------------------------------------------- E3: min. liczba próbek w liściu
wiersze = []
for leaf in [1, 5, 10, 20, 50, 100, 200]:
    for d in [best_depth, None]:
        r = ocen(DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf,
                                        random_state=RS))
        wiersze.append({"max_depth": "brak" if d is None else d,
                        "min_samples_leaf": leaf, **r})
e3 = zapisz(pd.DataFrame(wiersze), "E3_min_samples_leaf")

fig, ax = plt.subplots(figsize=(9, 4.5))
for d, g in e3.groupby("max_depth", sort=False):
    ax.plot(g["min_samples_leaf"], g["f1_macro"], "o-", label=f"max_depth={d}")
ax.set_xscale("log")
ax.set_xlabel("min_samples_leaf (skala log.)")
ax.set_ylabel("F1-macro – zbiór testowy")
ax.set_title("Wpływ minimalnej liczby próbek w liściu")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "E3_min_samples_leaf.png", dpi=150)

# ------------------------------------------- E4: kryterium i wagi klas
wiersze = []
for crit in ["gini", "entropy"]:
    for cw in [None, "balanced"]:
        r = ocen(DecisionTreeClassifier(max_depth=best_depth, criterion=crit,
                                        class_weight=cw, random_state=RS))
        wiersze.append({"criterion": crit, "class_weight": cw or "brak", **r})
e4 = zapisz(pd.DataFrame(wiersze), "E4_kryterium_wagi")

# czułość poszczególnych stylów bez ważenia i z ważeniem klas (indeks Giniego)
klasy = y.value_counts().index
czulosc = {}
for cw in [None, "balanced"]:
    m = DecisionTreeClassifier(max_depth=best_depth, class_weight=cw, random_state=RS)
    m.fit(X_train, y_train)
    czulosc[cw or "brak"] = recall_score(y_test, m.predict(X_test), labels=klasy,
                                         average=None)
zapisz(pd.DataFrame(czulosc, index=klasy).rename_axis("klasa").reset_index(),
       "E4_czulosc_klas")

# ------------------------------------------- E5: GridSearchCV (5-fold)
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [6, 8, 10, 12, 14, None],
    "min_samples_leaf": [1, 5, 10, 20, 50],
    "class_weight": [None, "balanced"],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
gs = GridSearchCV(DecisionTreeClassifier(random_state=RS), param_grid,
                  scoring="f1_macro", cv=cv, n_jobs=-1)
t0 = time.perf_counter()
gs.fit(X_train, y_train)
t_gs = time.perf_counter() - t0
n_kombinacji = len(gs.cv_results_["params"])
print(f"\nGridSearchCV: {n_kombinacji} kombinacji x 5 foldów, czas {t_gs:.1f} s")
print("Najlepsze parametry:", gs.best_params_)
print(f"Najlepszy F1-macro (CV): {gs.best_score_:.4f}")

top = (pd.DataFrame(gs.cv_results_)
       .sort_values("rank_test_score")
       .head(10)[["param_criterion", "param_max_depth", "param_min_samples_leaf",
                  "param_class_weight", "mean_test_score", "std_test_score",
                  "mean_fit_time"]])
top.columns = ["criterion", "max_depth", "min_samples_leaf", "class_weight",
               "f1_cv_srednia", "f1_cv_odch", "t_fit_s"]
top = top.fillna("brak")
zapisz(top, "E5_gridsearch_top10")

# ------------------------------------------- Model końcowy
best = gs.best_estimator_
wynik = ocen(best)
wynik_df = pd.DataFrame([{**gs.best_params_, **wynik,
                          "f1_cv": gs.best_score_, "t_gridsearch_s": t_gs}])
zapisz(wynik_df.fillna("brak"), "model_koncowy")

y_pred = best.predict(X_test)
raport = classification_report(y_test, y_pred, output_dict=True)
raport_df = (pd.DataFrame(raport).T.drop(index=["accuracy"])
             .reset_index().rename(columns={"index": "klasa"}))
zapisz(raport_df, "raport_klasyfikacji")

klasy = y.value_counts().index
cm = confusion_matrix(y_test, y_pred, labels=klasy, normalize="true")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", xticklabels=klasy,
            yticklabels=klasy, ax=ax, cbar_kws={"label": "Odsetek klasy rzeczywistej"})
ax.set_xlabel("Klasa przewidziana")
ax.set_ylabel("Klasa rzeczywista")
ax.set_title("Znormalizowana macierz pomyłek – drzewo decyzyjne (model końcowy)")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(OUT / "macierz_pomylek.png", dpi=150)

waznosc = (pd.Series(best.feature_importances_, index=X.columns)
           .sort_values(ascending=False))
zapisz(waznosc.rename("waznosc").rename_axis("cecha").reset_index(),
       "waznosc_cech")
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.barplot(x=waznosc.values, y=waznosc.index, color="#2c5f2d", ax=ax)
ax.set_xlabel("Ważność cechy (spadek nieczystości)")
ax.set_ylabel("")
ax.set_title("Ważność cech – drzewo decyzyjne")
fig.tight_layout()
fig.savefig(OUT / "waznosc_cech.png", dpi=150)

fig, ax = plt.subplots(figsize=(22, 9))
plot_tree(best, max_depth=2, feature_names=X.columns, class_names=best.classes_,
          filled=True, impurity=False, proportion=True, fontsize=8, ax=ax)
ax.set_title("Górne poziomy drzewa końcowego (głębokość 0–2)")
fig.tight_layout()
fig.savefig(OUT / "drzewo_struktura.png", dpi=150)

print("\nZapisano wyniki w:", OUT)
