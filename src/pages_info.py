"""Page « Données et méthode » : pipeline, points d'attention, dictionnaire des variables."""
import pandas as pd
import streamlit as st

from src.ui import cadre, decimal, euros, nombre, note, pourcent, tableau

DICTIONNAIRE = [
    ("nucon", "Numéro du contrat (avec nusoc, identifie un contrat)", "contrats"),
    ("nusoc", "Numéro du client (société)", "contrats / clients"),
    ("date_souscription", "Date de souscription du contrat", "calculée (acreco, mcreco, jcreco)"),
    ("acreco", "Année de souscription", "contrats"),
    ("mois_num / mois_nom", "Mois de souscription (numéro et nom)", "calculée"),
    ("trimestre / saison", "Trimestre (T1 à T4) et saison de souscription", "calculée"),
    ("usage", "Usage du véhicule : domicile-travail, promenade, professionnel", "contrats (usagco1)"),
    ("formule", "Formule de garanties : RC, RCvol (RC + vol), DTA (tous accidents), RCHC (RC hors circulation)", "calculée (g01co, g03co, g09co, g22co)"),
    ("prmaco", "Prime du contrat (€)", "contrats"),
    ("pfco", "Puissance fiscale (CV)", "véhicules"),
    ("cateco", "Catégorie : M = moto, C = cyclo", "contrats"),
    ("utimot / type_vehicule", "Code et libellé du type de véhicule (Scooter, Trail, Hypersport...)", "véhicules + dictionnaire"),
    ("age", "Âge = 2025 − année de naissance (fictif pour les sociétés)", "calculée"),
    ("tr_age", "Tranche d'âge : - de 30, 30-50, 51 - 64, 65 et +", "calculée"),
    ("classe_age", "moins 30 ans / plus 30 ans (âge < 30)", "calculée"),
    ("sexe", "homme, femme ou société (codage conservé du SQL)", "clients (sexsoc)"),
    ("type_client", "particulier ou société (personne morale)", "calculée"),
    ("sitmat", "Situation familiale (codes NC, N, O, STE non détaillés dans le dictionnaire)", "clients"),
    ("profession", "Profession regroupée (employé, cadre, étudiant...)", "clients (cspsoc)"),
    ("cdepso / dept", "Code et nom du département du client", "clients + référentiel"),
    ("anciennete_contrat", "Ancienneté = 2025 − année de souscription", "calculée"),
    ("prime_par_puissance", "Prime ÷ puissance fiscale (vide si la puissance vaut 0)", "calculée"),
]


def donnees_methode(base):
    st.title("📘 Données et méthode")
    st.caption("D'où viennent les chiffres de ce dashboard, et ce qu'il faut savoir avant de les interpréter.")
    t1, t2, t3, t4 = st.tabs(["🧭 Pipeline", "⚠️ Points d'attention", "📖 Dictionnaire", "🔎 Explorer les données"])

    with t1:
        etapes = [
            ("1 · Charger", "3 fichiers CSV : clients, contrats, véhicules", "`pd.read_csv`"),
            ("2 · Nettoyer", "âge, tranches, libellés, formule, prime en nombre", "`np.select`, `.map`"),
            ("3 · Joindre", "contrats ⋈ véhicules ⋈ clients ⋈ départements", "`merge`"),
            ("4 · Table finale", f"{nombre(len(base))} contrats × {base.shape[1] - 2} colonnes", "`base_finale.csv`"),
            ("5 · Machine learning", "prime, moins de 30 ans, segments", "scikit-learn"),
            ("6 · Dashboard", "ce que vous regardez", "Streamlit + Plotly"),
        ]
        colonnes = st.columns(6)
        for colonne, (titre, texte, outil) in zip(colonnes, etapes):
            with colonne:
                with cadre(190):
                    st.markdown(f"**{titre}**")
                    st.caption(texte)
                    st.markdown(outil)
        st.markdown("""
**Le traitement est fait en Python (pandas, numpy)** et reprend les règles de la version SQL / DuckDB : mêmes jointures
(`contrats ⋈ véhicules` sur le contrat, puis `⋈ clients`, puis `⋈ départements` à gauche), mêmes filtres (garantie RC ou RC hors circulation),
mêmes regroupements. Le notebook `01_nettoyage_et_jointures.ipynb` détaille chaque étape et vérifie qu'on retrouve les chiffres du Power BI
(1 739 contrats, 1 255 clients, mêmes tranches d'âge et mêmes parts de formules).
""")

    with t2:
        societes = base[base["type_client"] == "société"]
        fictifs = int(((societes["age"] == 75)).sum())
        note(f"**Âge fictif des sociétés.** {nombre(len(societes))} contrats ({societes['nusoc'].nunique()} clients) sont des sociétés ; presque toutes ont "
             f"01/01/1950 comme « date de naissance » (**{nombre(fictifs)} contrats à 75 ans**). Elles gonflent la tranche « 65 et + » : "
             f"{nombre(((base['tr_age'] == '65 et +') & (base['type_client'] == 'société')).sum())} des {nombre((base['tr_age'] == '65 et +').sum())} contrats de cette tranche. "
             "Les analyses d'âge (moins de 30 ans, segmentation) ne portent donc que sur les **particuliers**.", "alerte")
        note(f"**« Prime moyenne » du Power BI.** Le chiffre **129,6 €** du Power BI est la moyenne de la **prime par puissance fiscale** (prime ÷ CV). "
             f"La prime moyenne est de **{euros(base['prmaco'].mean(), 1)}** (médiane {euros(base['prmaco'].median(), 1)}). Ce dashboard affiche les deux, avec leur nom exact.", "alerte")
        note("**Moins de 30 ans.** Dans la version SQL, les clients de 30 ans exactement étaient « moins de 30 ans » dans `classe_age` mais « 30-50 » dans `tr_age`. "
             "Ici le seuil est le même partout : **âge strictement inférieur à 30 ans** (114 contrats, comme dans le graphique du Power BI).", "info")
        note("**Codage du sexe.** Le dictionnaire des variables indique 1 = Femme et 2 = Homme ; le SQL fait l'inverse (comme la norme INSEE). "
             f"La répartition ({nombre((base['sexe'] == 'homme').sum())} contrats « homme » pour {nombre((base['sexe'] == 'femme').sum())} « femme ») donne raison au SQL, "
             "mais **ce point est à confirmer auprès de la source**.", "alerte")
        note("**Limites du machine learning.** Peu de données (1 739 contrats), peu de jeunes (114 contrats, 87 clients), et des variables importantes absentes de la table "
             "(bonus-malus `bomaco`, classe d'expérience `clasco`, fractionnement `fracco`). Les modèles servent à **comprendre et cibler**, pas à fixer un tarif.", "info")

    with t3:
        tableau(pd.DataFrame(DICTIONNAIRE, columns=["Colonne", "Signification", "Origine"]), hide_index=True)

    with t4:
        c = st.columns([3, 1])
        colonnes = c[0].multiselect("Colonnes à afficher", list(base.columns), default=["nucon", "nusoc", "date_souscription", "formule", "prmaco", "pfco", "age", "type_client", "dept"])
        c[1].download_button("⬇️ Télécharger la table complète (CSV)", base.drop(columns=["log_prime", "moins_30"]).to_csv(index=False).encode("utf-8"),
                             file_name="base_finale.csv", mime="text/csv")
        tableau(base[colonnes] if colonnes else base, hide_index=True, height=480)
        st.caption(f"{nombre(len(base))} lignes · {base.shape[1]} colonnes (dont `log_prime` et `moins_30`, ajoutées pour le machine learning).")
