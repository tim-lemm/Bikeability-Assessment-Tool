import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans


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
    from utils_latent_class import *

    base_csv = "data/survey/data-base.csv"
    personnes_csv = "data/survey/data-personnes.csv"
    photos_csv = "data/survey/data-photos.csv"

    df = lc_load_and_prepared_data(base_csv, personnes_csv, photos_csv)
    df_personne = lc_transform_df_for_lc(df)
    df_personne_enc = lc_encode_df_for_lc(df_personne)

    # X y split
    y = df_personne_enc[["note_mean"]].copy()
    X = df_personne_enc.drop(col_stat + col_note + ['id_personne'], axis=1).copy()

    inertias = elbow_method(X, k_range=range(1, 10))