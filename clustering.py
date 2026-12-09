import matplotlib.pyplot as plt

from config import *
from utils_clustering import *
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# Data preprocessing
base_csv = "data/survey/data-base.csv"
personnes_csv = "data/survey/data-personnes.csv"
photos_csv = "data/survey/data-photos.csv"

df = cl_load_and_preprocess_data(base_csv, personnes_csv, photos_csv)
df_base = cl_transform_df_for_lc(df)
df_base_enc = cl_encode_df_for_lc(df_base)

scaler = MinMaxScaler((1,5))
df_base_enc["note_std"] = scaler.fit_transform(df_base_enc[["note_std"]])

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 5), sharex=True)
dict_comb={"comb":[
    # ["note_1"],
    # ["note_1","note_7"],
    # ["note_1", "note_16"],
    # ["note_1","note_17"],
    # ["note_1", "note_17", "note_16", "note_7"],
    # [f"note_{i}" for i in range(1, 18)],
    ["note_mean"],
    ["note_med"],
    ["note_1", "note_med"],
    ["note_16", "note_med"],
    ["note_med", "note_mean"],
    col_stat
],
    # "labels":["1","1 and 7","1 and 16","1 and 17","1,7,16 and 17","all"
    "labels":[ "mean", "med","1 and med", "16 and med","med and mean","all_stats"
]}

for comb, label in zip(dict_comb["comb"], dict_comb["labels"]) :
    df_personne_enc = df_base_enc.copy()
    df_personne = df_base.copy()
    # Données d'entrée pour le clustering K-Means
    cols_to_drop = (
        [c for c in col_stat if c not in comb]
        + col_features_people
        + [c for c in col_note if c not in comb]
        + ["id_personne", "class_man"]
    )
    X_base_km = df_personne_enc.drop(columns=cols_to_drop).copy()

    dict_result = {
        "nbr_classes": [],
        "silhouette_global": [],
        "dbi_global": [],
        "total_inertia": [],
    }

    for k in range(2, 20):
        kmeans_model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init="auto",
        )

        labels_k = kmeans_model.fit_predict(X_base_km)
        col_k = f"class_km_{k}"
        df_personne[col_k] = labels_k

        # Évaluation des métriques de clustering
        df_metrics_km = eval_clustering_by_cluster(
            X_base_km,
            df_personne[col_k],
            "KMeans",
            model_inertia=kmeans_model.inertia_,
        )

        dict_result["nbr_classes"].append(k)
        dict_result["silhouette_global"].append(df_metrics_km["silhouette_global"].iloc[0])
        dict_result["dbi_global"].append(df_metrics_km["dbi_global"].iloc[0])
        dict_result["total_inertia"].append(kmeans_model.inertia_)

    df_results = pd.DataFrame(dict_result)
    if label == "all" or label == "all_stats":
        axes[0].plot(df_results["nbr_classes"], df_results["silhouette_global"], label=label, linewidth=2, color="black")
        axes[1].plot(df_results["nbr_classes"], df_results["dbi_global"], linewidth=2, color="black")
        axes[2].plot(df_results["nbr_classes"], df_results["total_inertia"], linewidth=2, color="black")
    else :
        axes[0].plot(df_results["nbr_classes"], df_results["silhouette_global"], label=label)
        axes[1].plot(df_results["nbr_classes"], df_results["dbi_global"])
        axes[2].plot(df_results["nbr_classes"], df_results["total_inertia"])


    axes[0].set_title("silhouette global")
    axes[0].set_ylabel("silhouette global")


    axes[1].set_title("dbi global")
    axes[1].set_ylabel("dbi global")


    axes[2].set_title("total inertia")
    axes[2].set_ylabel("total inertia")

for ax in axes:
    ax.set_xlabel("number of clusters")
    ax.set_xticks(df_results["nbr_classes"])
    ax.grid(True, alpha=0.3)
axes[0].legend(title="Photos used for clustering")

fig.tight_layout()
plt.show()
#
# k_choisi = 5
# comb_cible = ["note_1", "note_16"]
#
# # Préparation des données pour la combinaison choisie
# cols_to_drop = (
#     [c for c in col_stat if c not in comb_cible]
#     + col_features_people
#     + [c for c in col_note if c not in comb_cible]
#     + ["id_personne", "class_man"]
# )
# X_sub = df_base_enc.drop(columns=cols_to_drop).copy()
#
# model_sub = KMeans(n_clusters=k_choisi, random_state=RANDOM_STATE, n_init="auto")
# labels_sub = model_sub.fit_predict(X_sub)
#
# centroids = model_sub.cluster_centers_
#
# # Si X_sub a exactement ["note_1", "note_7"] dans cet ordre :
# idx_x = list(X_sub.columns).index(comb_cible[0])
# idx_y = list(X_sub.columns).index(comb_cible[1])
#
# fig, ax = plt.subplots()
#
# for cluster_id in sorted(set(labels_sub)):
#     mask = labels_sub == cluster_id
#     ax.scatter(
#         df_base.loc[mask, comb_cible[0]],
#         df_base.loc[mask, comb_cible[1]],
#         label=f"Cluster {cluster_id}",
#         alpha=0.6,
#     )
#
# # Affichage des centroïdes
# ax.scatter(
#     centroids[:, idx_x],
#     centroids[:, idx_y],
#     c="black",
#     marker="X",
#     s=180,
#     linewidths=1.2,
#     zorder=5,
# )
#
# # Optionnel : numéroter chaque centroïde
# for i, (cx, cy) in enumerate(zip(centroids[:, idx_x], centroids[:, idx_y])):
#     ax.annotate(
#         f"{i}",
#         (cx, cy),
#         textcoords="offset points",
#         xytext=(0, 8),
#         ha="center",
#     )
#
# ax.set_xlabel("note 1")
# ax.set_ylabel("note 7")
# ax.set_title(f"K-Means (k={k_choisi}) et centroïdes")
# ax.legend()
# plt.show()