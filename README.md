# Portefeuille d'assurance moto : nettoyage Python, Machine Learning et dashboard Streamlit

[![Ouvrir le dashboard Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aboubacark0-assurance-moto-python-ml-streamlit-dashboard-6rahzd.streamlit.app/)

**Dashboard en ligne** : <https://aboubacark0-assurance-moto-python-ml-streamlit-dashboard-6rahzd.streamlit.app/>

Ce projet reprend les **mêmes données** que le projet [PowerBI-data-analyse-exploratoire-commerciale](https://github.com/AboubacarK0/PowerBI-data-analyse-exploratoire-commerciale) (clients, contrats et véhicules d'un portefeuille d'assurance moto) et :

1. refait le **nettoyage et les jointures en Python** (pandas et numpy) au lieu de SQL / DuckDB ;
2. ajoute une partie **machine learning** avec des modèles de base, commentés ;
3. présente le tout dans un **dashboard Streamlit dynamique**, plus complet que la page Power BI d'origine.

**Présentation du projet (PowerPoint, 20 diapositives)** : [`docs/Presentation_Assurance_Moto_Python_ML.pptx`](docs/Presentation_Assurance_Moto_Python_ML.pptx)  
**Pitch à dire à l'oral (Word, en français et en anglais)** : [`docs/Pitch_Presentation_Assurance_Moto_FR_EN.docx`](docs/Pitch_Presentation_Assurance_Moto_FR_EN.docx)

## Aperçu du dashboard

| Vue d'ensemble (reprend le Power BI) | Temps et territoire |
|---|---|
| ![Vue d'ensemble](images/dashboard_vue_ensemble.png) | ![Temps et territoire](images/dashboard_temps_territoire.png) |

| Piste A : prédire la prime | Piste B : repérer les moins de 30 ans |
|---|---|
| ![Piste A](images/dashboard_ml_prime.png) | ![Piste B](images/dashboard_ml_jeunes.png) |

**Piste D : segmentation K-means**

![Piste D](images/dashboard_ml_segments.png)

## Contenu

| Étape | Fichier | Ce qu'on y fait |
|---|---|---|
| 1. Nettoyage et jointures | `notebooks/01_nettoyage_et_jointures.ipynb` | Traduction du SQL en pandas / numpy, vérification des chiffres du Power BI, export de `data/processed/base_finale.csv` |
| 2. Machine learning | `notebooks/02_machine_learning.ipynb` | Trois pistes, avec modèle de référence, métriques et commentaires |
| 3. Dashboard | `dashboard.py` ([version en ligne](https://aboubacark0-assurance-moto-python-ml-streamlit-dashboard-6rahzd.streamlit.app/)) | Application Streamlit : 4 pages descriptives, 3 pages de machine learning, 1 page de méthode |
| 4. Présentation | [`docs/Presentation_Assurance_Moto_Python_ML.pptx`](docs/Presentation_Assurance_Moto_Python_ML.pptx) | Diaporama de 20 diapositives : données et choix de préparation, portefeuille, trois pistes de machine learning, dashboard, limites |
| 5. Pitch | [`docs/Pitch_Presentation_Assurance_Moto_FR_EN.docx`](docs/Pitch_Presentation_Assurance_Moto_FR_EN.docx) | Texte à dire diapo par diapo, version express d'une minute et questions probables, en français et en anglais |

### Les trois pistes de machine learning

| Piste | Question | Modèles | Résultat principal |
|---|---|---|---|
| **A. Prime** | Qu'est-ce qui fait varier le prix d'un contrat ? | Régression linéaire, arbre de décision | Régression linéaire : R² **0,44**, erreur moyenne **178 €** (contre 245 € en prédisant toujours la moyenne). L'arbre fait moins bien : R² 0,24. |
| **B. Moins de 30 ans** | Quels profils de contrats correspondent à un jeune client ? | Régression logistique, arbre de décision | AUC **0,82** en validation croisée pour la logistique, mais précision d'environ **21 %** : on repère des profils, pas des individus. |
| **D. Segments** | Quels groupes de contrats se ressemblent ? | K-means | 4 segments (silhouette 0,33) : des groupes utiles à décrire, mais qui se chevauchent. |

Les valeurs par défaut du dashboard sont celles des notebooks : on y retrouve exactement les mêmes résultats, et on peut ensuite modifier les réglages (profondeur de l'arbre, seuil de décision, nombre de segments...).

## Lancer le projet

```bash
git clone <adresse-du-depot>
cd Assurance-Moto-Python-ML-Streamlit
pip install -r requirements.txt
```

Ouvrir le dashboard :

```bash
streamlit run dashboard.py
```

Les notebooks (déjà exécutés, leurs résultats sont visibles) se rouvrent avec Jupyter ou VS Code (`pip install notebook` si besoin). Les exécuter depuis le dossier `notebooks/`, dans l'ordre 01 puis 02 : le premier recrée `data/processed/base_finale.csv`.

## Ce qui change par rapport à la version SQL / Power BI

| Sujet | Version SQL / Power BI | Ici |
|---|---|---|
| **Moins de 30 ans** | `tr_age` classait les clients de **30 ans** dans « 30-50 », mais `classe_age` les classait « moins 30 ans » : 114 contrats d'un côté, 185 de l'autre | Un seul seuil partout : **âge < 30 ans** (114 contrats, comme le graphique du Power BI) |
| **« Prime moyenne : 129,6 € »** | C'est la moyenne de `prime_par_puissance` (prime ÷ puissance fiscale) | On affiche **les deux** : prime moyenne **508,7 €** et prime moyenne par CV **129,6 €** |
| **Libellé du sexe** | `sociétaire` | `société` (terme du dictionnaire des variables) |
| **Type de véhicule** | Code (`SB`, `HYS`...) | Code **et libellé** (Sport Basique, Hypersport...) issu du dictionnaire des variables |
| **Type de client** | Absent | Colonne `type_client` (particulier / société), voir ci-dessous |

Tout le reste est identique : on a vérifié, ligne à ligne, que la table obtenue en Python est la même que celle produite par DuckDB (mêmes 1 739 contrats, mêmes valeurs), aux deux écarts volontaires ci-dessus (libellé « société » et seuil des 30 ans).

## Points d'attention sur les données

- **L'âge des sociétés est fictif.** 187 contrats (44 clients) sont des sociétés ; la plupart ont le **01/01/1950** comme « date de naissance », donc **75 ans** (182 de leurs 187 contrats). Sur les 325 contrats de la tranche « 65 et + » du Power BI, **182 sont des sociétés** : seuls 143 sont de vrais particuliers. Les analyses d'âge (piste B, K-means) ne portent donc que sur les **particuliers**, et le dashboard permet de filtrer par type de client.
- **Codage du sexe à confirmer.** Le dictionnaire indique `sexsoc` 1 = Femme et 2 = Homme ; le SQL (et la norme INSEE) font l'inverse. La répartition (1 409 contrats « homme » pour 143 « femme ») donne raison au SQL, que l'on a conservé, mais **c'est à confirmer auprès de la source**.
- **Le score de la piste B n'est pas une probabilité.** Pour que le modèle tienne compte des jeunes (7,3 % des contrats), on pondère la classe rare : les scores sont alors volontairement gonflés. Ils servent à **classer** les contrats, pas à mesurer un risque.
- **Peu de données.** 1 739 contrats, 114 contrats de jeunes (87 clients) : les résultats de la piste B sont fragiles, d'où la validation croisée.
- **Variables inutilisées.** Le bonus-malus (`bomaco`), la classe d'expérience (`clasco`) et le fractionnement (`fracco`) existent dans les fichiers bruts mais pas dans la table finale : ils amélioreraient sans doute la prédiction de la prime.

## Choix techniques (niveau débutant)

- **Traitement :** uniquement `pandas` et `numpy` (`np.select` à la place des `CASE WHEN`, `merge` à la place des `JOIN`).
- **Machine learning :** `scikit-learn`, avec des modèles de base (régression linéaire, régression logistique, arbre de décision, K-means). Chaque piste est comparée à un **modèle de référence** et séparée en entraînement / test **par client** (un client n'est jamais à la fois dans les deux), ce qui évite des scores trop beaux.
- **Dashboard :** `streamlit` et `plotly`. La carte utilise un fichier local (`data/geo/departements.geojson`) : **aucune connexion internet n'est nécessaire** pour l'afficher.

## Structure du dépôt

```text
.
├── dashboard.py               # Application Streamlit (point d'entrée)
├── requirements.txt
├── .streamlit/config.toml     # Thème du dashboard
├── data/
│   ├── raw/                   # Fichiers d'origine (clients, contrats, véhicules, dictionnaire)
│   ├── processed/             # base_finale.csv (produit par le notebook 01)
│   └── geo/                   # Fond de carte des départements
├── docs/
│   ├── Presentation_Assurance_Moto_Python_ML.pptx   # Présentation PowerPoint
│   └── Pitch_Presentation_Assurance_Moto_FR_EN.docx # Pitch en français et en anglais
├── notebooks/
│   ├── 01_nettoyage_et_jointures.ipynb
│   └── 02_machine_learning.ipynb
├── src/
│   ├── referentiels.py        # Codes -> libellés (départements, professions, véhicules...)
│   ├── modeles.py             # Fonctions de machine learning partagées (notebook et dashboard)
│   ├── ui.py                  # Aides du dashboard (formats, graphiques, cartes d'indicateurs)
│   ├── pages_descriptives.py  # Vue d'ensemble, profils, primes, temps et territoire
│   ├── pages_ml.py            # Pages des pistes A, B et D
│   └── pages_info.py          # Données et méthode
└── images/                    # Captures d'écran du dashboard
```

## Sources

- Données : fichiers `CLIENTS.csv`, `CONTRATS-2.csv`, `VEHICULES.csv` et dictionnaire des variables du projet Power BI d'origine.
- Fond de carte des départements : [france-geojson](https://github.com/gregoiredavid/france-geojson) (version simplifiée ; voir ce dépôt pour l'origine des données et leur licence).
