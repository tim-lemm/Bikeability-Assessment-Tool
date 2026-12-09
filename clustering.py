from stepmix.stepmix import StepMix
from config import *
from utils_clustering import *
from sklearn.cluster import KMeans

# Data preprocessing
base_csv = "data/survey/data-base.csv"
personnes_csv = "data/survey/data-personnes.csv"
photos_csv = "data/survey/data-photos.csv"

df = cl_load_and_preprocess_data(base_csv, personnes_csv, photos_csv)
df_personne = cl_transform_df_for_lc(df)
df_personne_enc = cl_encode_df_for_lc(df_personne)

# X y split
y = df_personne_enc[["note_mean"]].copy()
X = df_personne_enc.drop(col_stat + col_note + ['id_personne'], axis=1).copy()

# definition des paramétres
n_classes_sm = 4
n_classes_km = 3
max_depth = 5
criterion = "gini"
max_leaf_nodes = 30

stepmix_model = StepMix(
    n_components=n_classes_sm,
    n_steps=3,
    random_state=RANDOM_STATE,
    measurement="continuous",
    verbose=True
)
stepmix_model.fit(X, y)

kmeans_model = KMeans(
    n_clusters=n_classes_km,
    random_state=RANDOM_STATE,
    n_init="auto",
)

# kmeans_model = KModes(
#     n_classes, init="Cao", n_init=1, verbose=1
# )
# prediction de la class pour chaque réponses
X["class"] = stepmix_model.predict(X)
df_personne["class_lc"] = X["class"]
X["class_km"] = kmeans_model.fit_predict(X.drop("class", axis=1))
df_personne["class_km"] = X["class_km"]


other_cols = [c for c in df_personne.columns if c not in col_note and c not in col_stat]
long_df = df_personne.melt(
    id_vars=other_cols,
    value_vars=col_note,
    var_name="col_note",
    value_name="note",
)
long_df["id_photo"] = long_df["col_note"].str.replace("note_", "", regex=False).astype(int)
long_df.drop(["col_note"], axis=1, inplace=True)
# 2. DataFrame des statistiques par (class, note_id)
for type_class in ["class_lc", "class_km", "class_man"]:
    stats_df = (
        long_df.groupby([type_class], as_index=False)["note"]
        .agg(
            count="count",
            mean="mean",
            std="std",
            min="min",
            q25=lambda s: np.percentile(s, 25),
            median="median",
            q75=lambda s: np.percentile(s, 75),
            max="max",
        )
        .sort_values([type_class])
        .reset_index(drop=True)
    )

    print(stats_df.to_string())

df = df.merge(df_personne[["class_lc","class_km","id_personne"]], on = "id_personne", how = "left")
X = df.drop(["note", 'id_photo', "job", "gender", "type_bike", "age", "bike_use_frequency", "electric_bike", "bike_ownership"], axis=1).copy()
# X = df.drop(["note", 'id_photo'], axis=1).copy()

y = df["note"]

#evaluation des clusters
# Features utilisées pour le clustering (sans les colonnes de classes ajoutées ensuite)
X_clust = X.drop(
    ["note", "id_photo", "job", "gender", "type_bike", "age",
     "bike_use_frequency", "electric_bike", "bike_ownership",
     "id_personne", "class_lc", "class_km"],
    axis=1, errors="ignore"
)
# Si df_personne_enc est utilisé pour le clustering :
X_clust_lc = df_personne_enc.drop(col_stat + col_note + ["id_personne"], axis=1).copy()
X_clust_km = X_clust_lc.copy()
X_clust_man = X_clust_lc.copy()


# Évaluation pour KMeans et StepMix (sur df_personne_enc)
df_metrics_km = eval_clustering_by_cluster(
    X_clust_km,
    df_personne["class_km"],
    "KMeans",
    model_inertia=kmeans_model.inertia_,
)

df_metrics_lc = eval_clustering_by_cluster(
    X_clust_lc,
    df_personne["class_lc"],
    "StepMix",
    model_inertia=None,
)

df_metrics_man = eval_clustering_by_cluster(X_clust_man,
                                            df_personne["class_man"],
                                            "Manual",
                                            model_inertia=None)

cluster_metrics_all = pd.concat([df_metrics_km, df_metrics_lc, df_metrics_man], ignore_index=True)
