from config import *
from utils_clustering import *
from sklearn.cluster import KMeans

# Data preprocessing
base_csv = "data/survey/data-base.csv"
personnes_csv = "data/survey/data-personnes.csv"
photos_csv = "data/survey/data-photos.csv"

df = cl_load_and_preprocess_data(base_csv, personnes_csv, photos_csv)
df_base = cl_transform_df_for_lc(df)
df_base_enc = cl_encode_df_for_lc(df_base)

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 5), sharex=True)
dict_comb={"comb":[
    ["note_1"],
    ["note_1","note_7"],
    ["note_1", "note_16"],
    ["note_1","note_17"],
    ["note_1", "note_17", "note_16", "note_7"],
    [f"note_{i}" for i in range(1, 18)],
    # ["note_1", "note_med"]
],
    "labels":["1","1 and 7","1 and 16","1 and 17","1,7,16 and 17","all"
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
    if label == "all":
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