import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

from config import RANDOM_STATE


def elbow_method(
    X: np.ndarray,
    k_range: range = range(1, 11),
    random_state: int = 42,
    n_init: int | str = "auto",
    plot: bool = True,
) -> dict[int, float]:
    """Calcule l'inertie (WCSS) pour différentes valeurs de k avec K-Means
    et affiche éventuellement la courbe de la méthode du coude.

    Paramètres
    ----------
    X : np.ndarray ou DataFrame
        Données d'entrée (recommandé : données déjà mises à l'échelle / standardisées).
    k_range : range ou iterable, défaut range(1, 11)
        Valeurs du nombre de clusters à tester.
    random_state : int, défaut 42
        Graine aléatoire pour la reproductibilité.
    n_init : int ou "auto", défaut "auto"
        Nombre d'initialisations de centroïdes par valeur de k.
    plot : bool, défaut True
        Si True, trace la courbe inertie vs nombre de clusters.

    Retourne
    -------
    dict[int, float]
        Dictionnaire associant chaque k à son inertie.
    """
    inertias: dict[int, float] = {}

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        model.fit(X)
        inertias[k] = float(model.inertia_)

    if plot:
        ks = list(inertias.keys())
        vals = list(inertias.values())

        plt.figure(figsize=(8, 4.5))
        plt.plot(ks, vals, marker="o", linewidth=2)
        plt.xlabel("nbr clusters (k)")
        plt.ylabel("Inertia")
        plt.xticks(ks)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

    return inertias


# --- Exemple d'utilisation ---
if __name__ == "__main__":
    from utils_clustering import *
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import  StratifiedGroupKFold
    from sklearn.preprocessing import OneHotEncoder

    base_csv = "data/survey/data-base.csv"
    personnes_csv = "data/survey/data-personnes.csv"
    photos_csv = "data/survey/data-photos.csv"

    df = cl_load_and_preprocess_data(base_csv, personnes_csv, photos_csv)
    df_personne = cl_transform_df_for_lc(df)
    df_personne_enc = cl_encode_df_for_lc(df_personne)

    # X y split
    y = df_personne_enc[["note_mean"]].copy()
    X = df_personne_enc.drop(col_stat + col_note + ['id_personne'], axis=1).copy()

    inertias = elbow_method(X, k_range=range(1, 10))

    df = df.merge(df_personne[["id_personne"]], on="id_personne", how="left")
    X = df.drop(["note", 'id_photo'], axis=1).copy()
    y = df["note"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sgkf.split(X, y, groups=X["id_personne"]))

    X_train = X.iloc[train_idx].drop(["id_personne"], axis=1)
    y_train = y.iloc[train_idx]
    X_test = X.iloc[test_idx].drop(["id_personne"], axis=1)
    y_test = y.iloc[test_idx]
    encoder = OneHotEncoder(dtype="int", sparse_output=False, drop="first", handle_unknown="ignore")
    cols_to_encode = [c for c in X_train.columns if c not in ["class_lc", "class_km", "class_man"]]
    X_train_enc_arr = encoder.fit_transform(X_train[cols_to_encode])
    encoded_cols = encoder.get_feature_names_out(cols_to_encode)
    X_train_enc = pd.DataFrame(X_train_enc_arr, columns=encoded_cols, index=X_train.index)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid={"max_depth": [2, 3, 4, 5, 6, 8, 10, 15, None],
                    "criterion": ["gini", "entropy"],
                    "max_leaf_nodes": [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]},
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train_enc, y_train)

    print("Meilleur max_depth :", grid.best_params_["max_depth"])
    print("Meilleur max_leaf_nodes :", grid.best_params_["max_leaf_nodes"])
    print("Meilleur criterion :", grid.best_params_["criterion"])
    print("Meilleur score CV  :", grid.best_score_)