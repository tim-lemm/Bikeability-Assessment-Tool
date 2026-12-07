from stepmix.stepmix import StepMix
from config import *
from utils_latent_class import *
from sklearn.linear_model import LinearRegression, RidgeCV, LogisticRegression, Perceptron, SGDClassifier, Lasso
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split,StratifiedGroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, precision_score, accuracy_score, davies_bouldin_score, silhouette_score, silhouette_samples
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeClassifier
from kmodes.kmodes import KModes
from sklearn.ensemble import GradientBoostingClassifier
import matplotlib.pyplot as plt

# Data preprocessing
base_csv = "data/survey/data-base.csv"
personnes_csv = "data/survey/data-personnes.csv"
photos_csv = "data/survey/data-photos.csv"

df = lc_load_and_prepared_data(base_csv, personnes_csv, photos_csv)
df_personne = lc_transform_df_for_lc(df)
df_personne_enc = lc_encode_df_for_lc(df_personne)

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


def eval_clustering_by_cluster(X_data, labels, model_name, model_inertia=None):
  labels = np.asarray(labels)
  sample_sil = silhouette_samples(X_data, labels)
  global_sil = silhouette_score(X_data, labels)
  dbi = davies_bouldin_score(X_data, labels)

  # Calcul de la WSS (inertie intra-cluster) par cluster à partir du centroïde du cluster
  wss_by_cluster = {}
  counts_by_cluster = {}
  for c in np.sort(np.unique(labels)):
    mask = labels == c
    centroid = X_data[mask].mean(axis=0)
    wss_by_cluster[c] = np.sum((X_data[mask].to_numpy() - centroid.to_numpy()) ** 2)
    counts_by_cluster[c] = int(mask.sum())

  total_wss = sum(wss_by_cluster.values())
  inertia_to_report = model_inertia if model_inertia is not None else total_wss

  print(f"\n=== {model_name} ===")
  print(f"Global Silhouette Score : {global_sil:.4f}")
  print(f"Davies-Bouldin Index    : {dbi:.4f}")
  print(f"Total Inertia / WSS     : {inertia_to_report:.4f}")

  rows = []
  for c in np.sort(np.unique(labels)):
    mask = labels == c
    rows.append({
        "model": model_name,
        "cluster": c,
        "n_samples": counts_by_cluster[c],
        "mean_silhouette": sample_sil[mask].mean(),
        "inertia_wss": wss_by_cluster[c],
        "inertia_share_%": 100.0 * wss_by_cluster[c] / total_wss if total_wss > 0 else 0.0,
        "dbi_global": dbi,
        "silhouette_global": global_sil,
    })

  cluster_metrics_df = pd.DataFrame(rows)
  print(cluster_metrics_df.to_string(index=False))
  return cluster_metrics_df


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




sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(sgkf.split(X, y, groups=X["id_personne"]))

X_train = X.iloc[train_idx].drop(["id_personne"], axis=1)
y_train = y.iloc[train_idx]
X_test = X.iloc[test_idx].drop(["id_personne"], axis=1)
y_test = y.iloc[test_idx]

# changement d'encodage pour la regression linéaire
cols_to_encode = [c for c in X_train.columns if c not in ["class_lc", "class_km", "class_man"]]
results = []
def record_result(name_class, nbr_classe, name_model, y_tr, y_tr_pred, y_te, y_te_pred):
    results.append(
        {
            "name_class": name_class,
            "nbr_classe": nbr_classe,
            "name_model": name_model,
            "MSE train": mean_squared_error(y_tr, y_tr_pred),
            "MSE_test": mean_squared_error(y_te, y_te_pred),
            "Accuracy_train": accuracy_score(y_tr, np.rint(y_tr_pred)),
            "Accuracy_test": accuracy_score(y_te, np.rint(y_te_pred)),
        }
    )
# regression pour chaque class
for type_class in ["class_lc", "class_km", "class_man"]:
    name_class = type_class.removeprefix("class_").upper()


    for nbr_class in sorted(X_train[type_class].unique()):
        encoder = OneHotEncoder(dtype="int", sparse_output=False, drop="first", handle_unknown="ignore")
        X_train_enc_arr = encoder.fit_transform(X_train[cols_to_encode])
        encoded_cols = encoder.get_feature_names_out(cols_to_encode)
        X_train_enc = pd.DataFrame(X_train_enc_arr, columns=encoded_cols, index=X_train.index)
        X_train_enc[type_class] = X_train[type_class]

        X_test_enc_arr = encoder.transform(X_test[cols_to_encode])
        X_test_enc = pd.DataFrame(X_test_enc_arr, columns=encoded_cols, index=X_test.index)
        X_test_enc[type_class] = X_test[type_class]

        X_train_class = X_train_enc[X_train_enc[type_class] == nbr_class].drop([type_class], axis=1)
        X_test_class = X_test_enc[X_test_enc[type_class] == nbr_class].drop([type_class], axis=1)
        y_train_class = y_train.loc[X_train_class.index]
        y_test_class = y_test.loc[X_test_class.index]

        model_lr = LinearRegression()
        model_lr.fit(X_train_class, y_train_class)

        y_train_pred_lr = model_lr.predict(X_train_class)
        y_test_pred_lr = model_lr.predict(X_test_class)

        r2_train = r2_score(y_train_class, y_train_pred_lr)
        r2_test = r2_score(y_test_class, y_test_pred_lr)

        acc_train = accuracy_score(y_train_class, np.rint(y_train_pred_lr))
        acc_test = accuracy_score(y_test_class, np.rint(y_test_pred_lr))

        mse_train = mean_squared_error(y_train_class, y_train_pred_lr)
        mse_test = mean_squared_error(y_test_class, y_test_pred_lr)

        print(f"\n{name_class} - CLASS {nbr_class}: ")
        print(" -- Linear Regression: ")
        print(f"R2 train: {r2_train:.4f}, R2 test: {r2_test:.4f}")
        print(f"Accuracy score train: {acc_train:.4f}, Accuracy test: {acc_test:.4f}")
        print(f"MSE train: {mse_train:.4f}, MSE test: {mse_test:.4f}")

        encoder = OneHotEncoder(dtype="int", sparse_output=False, drop=None, handle_unknown="ignore")
        X_train_enc_arr = encoder.fit_transform(X_train[cols_to_encode])
        encoded_cols = encoder.get_feature_names_out(cols_to_encode)
        X_train_enc = pd.DataFrame(X_train_enc_arr, columns=encoded_cols, index=X_train.index)
        X_train_enc[type_class] = X_train[type_class]

        X_test_enc_arr = encoder.transform(X_test[cols_to_encode])
        X_test_enc = pd.DataFrame(X_test_enc_arr, columns=encoded_cols, index=X_test.index)
        X_test_enc[type_class] = X_test[type_class]

        X_train_class = X_train_enc[X_train_enc[type_class] == nbr_class].drop([type_class], axis=1)
        X_test_class = X_test_enc[X_test_enc[type_class] == nbr_class].drop([type_class], axis=1)
        y_train_class = y_train.loc[X_train_class.index]
        y_test_class = y_test.loc[X_test_class.index]

        model_dt = DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=max_depth, max_leaf_nodes=max_leaf_nodes,
                                       criterion=criterion)

        model_dt.fit(X_train_class, y_train_class)

        y_train_pred_dt = model_dt.predict(X_train_class)
        y_test_pred_dt = model_dt.predict(X_test_class)

        r2_train = r2_score(y_train_class, y_train_pred_dt)
        r2_test = r2_score(y_test_class, y_test_pred_dt)

        acc_train = accuracy_score(y_train_class, y_train_pred_dt)
        acc_test = accuracy_score(y_test_class, y_test_pred_dt)

        mse_train = mean_squared_error(y_train_class, y_train_pred_dt)
        mse_test = mean_squared_error(y_test_class, y_test_pred_dt)

        print(" -- Decision Tree: ")
        print(f"Accuracy score train: {acc_train:.4f}, Accuracy test: {acc_test:.4f}")
        print(f"MSE train: {mse_train:.4f}, MSE test: {mse_test:.4f}")

        encoder = OneHotEncoder(dtype="int", sparse_output=False, drop=None, handle_unknown="ignore")
        X_train_enc_arr = encoder.fit_transform(X_train[cols_to_encode])
        encoded_cols = encoder.get_feature_names_out(cols_to_encode)
        X_train_enc = pd.DataFrame(X_train_enc_arr, columns=encoded_cols, index=X_train.index)
        X_train_enc[type_class] = X_train[type_class]

        X_test_enc_arr = encoder.transform(X_test[cols_to_encode])
        X_test_enc = pd.DataFrame(X_test_enc_arr, columns=encoded_cols, index=X_test.index)
        X_test_enc[type_class] = X_test[type_class]

        X_train_class = X_train_enc[X_train_enc[type_class] == nbr_class].drop([type_class], axis=1)
        X_test_class = X_test_enc[X_test_enc[type_class] == nbr_class].drop([type_class], axis=1)
        y_train_class = y_train.loc[X_train_class.index]
        y_test_class = y_test.loc[X_test_class.index]

        model_gb = GradientBoostingClassifier(random_state=RANDOM_STATE)
        model_gb.fit(X_train_class, y_train_class)

        y_train_pred_gb = model_gb.predict(X_train_class)
        y_test_pred_gb = model_gb.predict(X_test_class)

        r2_train = r2_score(y_train_class, y_train_pred_gb)
        r2_test = r2_score(y_test_class, y_test_pred_gb)

        acc_train = accuracy_score(y_train_class, y_train_pred_gb)
        acc_test = accuracy_score(y_test_class, y_test_pred_gb)

        mse_train = mean_squared_error(y_train_class, y_train_pred_gb)
        mse_test = mean_squared_error(y_test_class, y_test_pred_gb)

        print(" -- Gradient Boosting Classifier: ")
        print(f"Accuracy score train: {acc_train:.4f}, accuracy test: {acc_test:.4f}")
        print(f"MSE train: {mse_train:.4f}, MSE test: {mse_test:.4f}")

        record_result(name_class, nbr_class, "LinearRegression", y_train_class, y_train_pred_lr, y_test_class,
                      y_test_pred_lr)
        record_result(name_class, nbr_class, "DecisionTreeClassifier", y_train_class, y_train_pred_dt, y_test_class,
                      y_test_pred_dt)
        record_result(name_class, nbr_class, "GradientBoostingClassifier", y_train_class, y_train_pred_gb, y_test_class,
                      y_test_pred_gb)
#Regression pour toutes les classes (baseline)

X_train_enc.drop([type_class], axis=1, inplace=True)
X_test_enc.drop([type_class], axis=1, inplace=True)
model = LinearRegression()
model.fit(X_train_enc, y_train)

y_train_pred_lr_all = model.predict(X_train_enc)
y_test_pred_lr_all = model.predict(X_test_enc)

r2_train = r2_score(y_train, y_train_pred_lr_all)
r2_test = r2_score(y_test, y_test_pred_lr_all)

acc_train = accuracy_score(y_train, np.rint(y_train_pred_lr_all))
acc_test = accuracy_score(y_test, np.rint(y_test_pred_lr_all))

mse_train = mean_squared_error(y_train, y_train_pred_lr_all)
mse_test = mean_squared_error(y_test, y_test_pred_lr_all)

print(f"\nALL CLASSES: ")
print(" -- Linear Regression: ")
print(f"R2 train: {r2_train:.4f}, R2 test: {r2_test:.4f}")
print(f"Accuracy score train: {acc_train:.4f}, accuracy test: {acc_test:.4f}")
print(f"MSE train: {mse_train:.4f}, MSE test: {mse_test:.4f}")

model = DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=max_depth, max_leaf_nodes=max_leaf_nodes,
                               criterion=criterion)
model.fit(X_train_enc, y_train)

y_train_pred_dt_all = model.predict(X_train_enc)
y_test_pred_dt_all = model.predict(X_test_enc)

r2_train = r2_score(y_train, y_train_pred_dt_all)
r2_test = r2_score(y_test, y_test_pred_dt_all)

acc_train = accuracy_score(y_train, y_train_pred_dt_all)
acc_test = accuracy_score(y_test, y_test_pred_dt_all)
mse_train = mean_squared_error(y_train, y_train_pred_dt_all)
mse_test = mean_squared_error(y_test, y_test_pred_dt_all)

print(" -- Decision Tree: ")
print(f"Accuracy score train: {acc_train:.4f}, Accuracy test: {acc_test:.4f}")
print(f"MSE train: {mse_train:.4f}, MSE test: {mse_test:.4f}")

model = GradientBoostingClassifier(random_state=RANDOM_STATE)
model.fit(X_train_enc, y_train)

y_train_pred_gb_all = model.predict(X_train_enc)
y_test_pred_gb_all = model.predict(X_test_enc)

r2_train = r2_score(y_train, y_train_pred_gb_all)
r2_test = r2_score(y_test, y_test_pred_gb_all)

acc_train = accuracy_score(y_train, y_train_pred_gb_all)
acc_test = accuracy_score(y_test, y_test_pred_gb_all)

mse_train = mean_squared_error(y_train, y_train_pred_gb_all)
mse_test = mean_squared_error(y_test, y_test_pred_gb_all)
print(" -- Gradient Boosting Classifier: ")

print(f"Accuracy score train: {acc_train:.4f}, accuracy test: {acc_test:.4f}")
print(f"MSE train: {mse_train:.4f}, MSE test: {mse_test:.4f}")

record_result("ALL", "ALL", "LinearRegression", y_train, y_train_pred_lr_all, y_test, y_test_pred_lr_all)
record_result("ALL", "ALL", "DecisionTreeClassifier", y_train, y_train_pred_dt_all, y_test, y_test_pred_dt_all)
record_result("ALL", "ALL", "GradientBoostingClassifier", y_train, y_train_pred_gb_all, y_test, y_test_pred_gb_all)

result_df = pd.DataFrame(
    results,
    columns=[
        "name_class",
        "nbr_classe",
        "name_model",
        "MSE train",
        "MSE_test",
        "Accuracy_train",
        "Accuracy_test",
    ],
)

print(result_df.to_string())
result_df.to_csv("outputs/cluster_benchmark/result_df.csv", index=False)

plot_df = result_df[result_df["nbr_classe"] != "ALL"].copy()

for class_type, df_sub in plot_df.groupby("name_class", sort=False):
  piv = df_sub.pivot(
      index="nbr_classe", columns="name_model", values="Accuracy_test"
  )

  ax = piv.plot(kind="bar", figsize=(8, 5), rot=0)
  ax.set_xlabel("Class")
  ax.set_ylabel("Test accuracy")
  ax.legend(
      loc="lower center",
      bbox_to_anchor=(0.5, 1.01),
      ncol=len(piv.columns),
      frameon=False,
  )
  ax.grid(axis="y", linestyle="--", alpha=0.4)
  plt.tight_layout(rect=[0, 0, 1, 0.92])
  plt.show()