"""Fonctions partagées par le notebook de machine learning et le dashboard Streamlit.

Tout est volontairement simple : pandas, numpy et quelques modèles de base de scikit-learn.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

GRAINE = 42  # même graine partout : les résultats sont reproductibles

# ---------------------------------------------------------------------------
# Variables utilisées par chaque piste
# ---------------------------------------------------------------------------
# Piste A : prédire la prime
PRIME_NUM = ["age", "pfco", "anciennete_contrat"]
PRIME_CAT = ["formule", "usage", "cateco", "sexe", "type_vehicule"]  # profession et situation n'apportent rien de plus

# Piste B : repérer les moins de 30 ans (on n'utilise PAS l'âge, sinon le modèle triche)
JEUNES_NUM = ["pfco", "log_prime", "anciennete_contrat"]
JEUNES_CAT = ["formule", "usage", "cateco", "sexe", "profession", "sitmat", "type_vehicule"]

# Piste D : segmentation des contrats de particuliers
KMEANS_VARIABLES = ["age", "log_prime", "pfco"]

LIBELLES = {
    "age": "Âge", "pfco": "Puissance fiscale", "anciennete_contrat": "Ancienneté du contrat",
    "prmaco": "Prime", "log_prime": "Prime (log)", "prime_par_puissance": "Prime par CV",
}


def charger_base(chemin="data/processed/base_finale.csv"):
    """Lit la table finale produite par le notebook 01 et ajoute deux colonnes utiles au ML."""
    base = pd.read_csv(chemin, parse_dates=["date_souscription"])
    base["log_prime"] = np.log(base["prmaco"])          # la prime est très étalée : on passe au log
    base["moins_30"] = (base["age"] < 30).astype(int)   # 1 = moins de 30 ans
    return base


def retirer_valeurs_extremes(base, quantile=0.995):
    """Retire les primes au-dessus du quantile choisi (quelques contrats très atypiques)."""
    seuil = base["prmaco"].quantile(quantile)
    return base[base["prmaco"] <= seuil].copy(), seuil


def encoder(base, num, cat):
    """Transforme les variables texte en colonnes 0/1 et garde les variables numériques.

    - on retire, pour chaque variable, la modalité LA PLUS FRÉQUENTE : c'est la modalité de
      référence, à laquelle les coefficients se comparent ;
    - on retire les colonnes strictement identiques (les 187 contrats « société » ont à la fois
      sexe = société, profession = personne morale et situation = STE : une seule colonne suffit).
    """
    X = pd.get_dummies(base[num + cat], columns=cat, dtype=float)
    for variable in cat:
        X = X.drop(columns=f"{variable}_{base[variable].mode()[0]}")
    return X.loc[:, ~X.T.duplicated()]


def encoder_une_ligne(base, ligne, num, cat, colonnes_modele):
    """Encode un contrat saisi à la main (simulateur) avec les mêmes colonnes que le modèle."""
    tout = pd.concat([base[num + cat], pd.DataFrame([ligne])[num + cat]], ignore_index=True)
    X = encoder(tout, num, cat).iloc[[-1]]
    return X.reindex(columns=colonnes_modele, fill_value=0.0)


def separer_par_client(X, y, groupes, test_size=0.2, graine=GRAINE):
    """Sépare entraînement / test SANS couper un client en deux.

    Un client peut avoir plusieurs contrats : si ses contrats étaient à la fois en entraînement
    et en test, le modèle « reverrait » le même client et les scores seraient trop beaux.
    """
    decoupe = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=graine)
    i_train, i_test = next(decoupe.split(X, y, groupes))
    return X.iloc[i_train], X.iloc[i_test], y.iloc[i_train], y.iloc[i_test]


def standardiser(X_train, X_test, colonnes_num):
    """Centre et réduit les colonnes numériques (moyenne 0, écart-type 1), calculé sur l'entraînement."""
    X_train, X_test = X_train.copy(), X_test.copy()
    echelle = StandardScaler().fit(X_train[colonnes_num])
    X_train[colonnes_num] = echelle.transform(X_train[colonnes_num])
    X_test[colonnes_num] = echelle.transform(X_test[colonnes_num])
    return X_train, X_test, echelle


# ---------------------------------------------------------------------------
# Piste A : régression de la prime
# ---------------------------------------------------------------------------
def evaluer_regression(y_log_reel, y_log_pred):
    """Métriques de la prime : R² (échelle log), erreur moyenne en euros, erreur relative médiane."""
    reel, pred = np.exp(y_log_reel), np.exp(y_log_pred)
    return {
        "R²": r2_score(y_log_reel, y_log_pred),
        "Erreur moyenne (€)": mean_absolute_error(reel, pred),
        "Erreur relative médiane (%)": float(np.median(np.abs(pred - reel) / reel) * 100),
    }


# ---------------------------------------------------------------------------
# Piste B : classification « moins de 30 ans »
# ---------------------------------------------------------------------------
def evaluer_classification(y_reel, proba, seuil=0.5):
    """Métriques de la classe « moins de 30 ans » pour un seuil de probabilité donné."""
    y_pred = (np.asarray(proba) >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_reel, y_pred, labels=[0, 1]).ravel()
    return {
        "Exactitude": float((vp + vn) / len(y_reel)),
        "Précision": float(precision_score(y_reel, y_pred, zero_division=0)),
        "Rappel": float(recall_score(y_reel, y_pred, zero_division=0)),
        "F1": float(f1_score(y_reel, y_pred, zero_division=0)),
        "AUC": float(roc_auc_score(y_reel, proba)) if len(set(y_reel)) > 1 else float("nan"),
        "VN": int(vn), "FP": int(fp), "FN": int(fn), "VP": int(vp),
    }


# ---------------------------------------------------------------------------
# Piste D : K-means
# ---------------------------------------------------------------------------
def preparer_kmeans(base, variables=KMEANS_VARIABLES):
    """Standardise les variables choisies : K-means utilise des distances, l'échelle compte."""
    return StandardScaler().fit_transform(base[variables].astype(float))


def lancer_kmeans(X_std, k, graine=GRAINE):
    return KMeans(n_clusters=k, n_init=10, random_state=graine).fit(X_std)


def courbe_k(X_std, k_max=8, graine=GRAINE):
    """Inertie (méthode du coude) et silhouette pour k = 2 ... k_max."""
    lignes = []
    for k in range(2, k_max + 1):
        m = lancer_kmeans(X_std, k, graine)
        lignes.append({"k": k, "inertie": m.inertia_, "silhouette": silhouette_score(X_std, m.labels_)})
    return pd.DataFrame(lignes)


def profil_clusters(base, labels):
    """Tableau de synthèse par cluster : taille, moyennes et modalités dominantes."""
    b = base.assign(cluster=labels)
    resume = b.groupby("cluster").agg(
        contrats=("nusoc", "size"),
        age_moyen=("age", "mean"),
        prime_mediane=("prmaco", "median"),
        puissance_moyenne=("pfco", "mean"),
        part_moins_30=("moins_30", "mean"),
        part_cyclo=("cateco", lambda s: (s == "C").mean()),
    )
    for colonne in ["formule", "profession", "type_vehicule", "usage"]:
        resume[colonne] = b.groupby("cluster")[colonne].agg(lambda s: s.value_counts().index[0])
    resume["part_" + "formule"] = b.groupby("cluster")["formule"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    return resume.round(2)
