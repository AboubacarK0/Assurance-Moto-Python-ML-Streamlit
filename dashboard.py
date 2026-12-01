"""Dashboard Streamlit : portefeuille d'assurance moto, analyse descriptive et machine learning.

Lancer :  streamlit run dashboard.py
"""
import streamlit as st

from src import pages_descriptives as descriptives
from src import pages_info, pages_ml, ui

st.set_page_config(page_title="Portefeuille moto · Dashboard", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}
h1 {font-size: 1.9rem !important; font-weight: 700 !important;}
h3 {margin-top: 1.2rem !important;}
.kpi-label {font-size: 0.82rem; color: #9AA4B2; font-weight: 600; letter-spacing: 0.02em;}
.kpi-valeur {font-size: 1.85rem; font-weight: 700; line-height: 1.25; color: #F3F6FA;}
.note {background: #1B2433; border-left: 4px solid #3B82F6; padding: 0.75rem 1rem; border-radius: 8px; margin: 0.6rem 0 0.9rem 0; font-size: 0.93rem;}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
section[data-testid="stSidebar"] {border-right: 1px solid #263041;}
</style>
""", unsafe_allow_html=True)

ui.reinitialiser_cles()
base = ui.charger_base()

# Chaque page est une fonction qui reçoit les données à afficher ; le routage se fait par ce dictionnaire.
PAGES = {
    "Vue d'ensemble": descriptives.vue_ensemble,
    "Profils clients": descriptives.profils,
    "Primes et garanties": descriptives.primes,
    "Temps et territoire": descriptives.temps_territoire,
    "A · Prédire la prime": lambda _: pages_ml.prime(),
    "B · Moins de 30 ans": lambda _: pages_ml.jeunes(),
    "D · Segments (K-means)": lambda _: pages_ml.segments(),
    "Données et méthode": pages_info.donnees_methode,
}
PAGES_AVEC_FILTRES = list(PAGES)[:4]

FILTRES = {
    "f_annee": ("acreco", "Année de souscription"),
    "f_formule": ("formule", "Formule"),
    "f_tranche": ("tr_age", "Tranche d'âge"),
    "f_sexe": ("sexe", "Sexe"),
    "f_categorie": ("cateco", "Catégorie"),
    "f_usage": ("usage", "Usage"),
    "f_profession": ("profession", "Profession"),
    "f_vehicule": ("type_vehicule", "Type de véhicule"),
    "f_dept": ("dept", "Département"),
}
DATE_MIN, DATE_MAX = base["date_souscription"].min().date(), base["date_souscription"].max().date()


def reinitialiser_filtres():
    for cle in FILTRES:
        st.session_state[cle] = []
    st.session_state["f_client"] = "Tous"
    st.session_state["f_periode"] = (DATE_MIN, DATE_MAX)


def barre_filtres():
    """Filtres façon « segments » du Power BI : une liste vide veut dire « tout »."""
    st.sidebar.markdown("#### Filtres")
    st.sidebar.slider("Période de souscription", min_value=DATE_MIN, max_value=DATE_MAX, value=(DATE_MIN, DATE_MAX), format="MM/YYYY", key="f_periode")
    st.sidebar.radio("Type de client", ["Tous", "Particuliers", "Sociétés"], horizontal=True, key="f_client")
    for cle, (colonne, titre) in FILTRES.items():
        options = sorted(base[colonne].unique()) if colonne != "tr_age" else ui.ORDRE_TRANCHES
        if colonne == "cateco":
            st.sidebar.multiselect(titre, options, key=cle, placeholder="Toutes", format_func={"M": "Moto", "C": "Cyclo"}.get)
        else:
            st.sidebar.multiselect(titre, options, key=cle, placeholder="Tous" if colonne != "dept" else "Tous (recherche possible)")
    st.sidebar.button("Réinitialiser les filtres", on_click=reinitialiser_filtres)


def appliquer_filtres(donnees):
    debut, fin = st.session_state.get("f_periode", (DATE_MIN, DATE_MAX))
    d = donnees[(donnees["date_souscription"].dt.date >= debut) & (donnees["date_souscription"].dt.date <= fin)]
    client = st.session_state.get("f_client", "Tous")
    if client == "Particuliers":
        d = d[d["type_client"] == "particulier"]
    elif client == "Sociétés":
        d = d[d["type_client"] == "société"]
    for cle, (colonne, _) in FILTRES.items():
        choix = st.session_state.get(cle, [])
        if choix:
            d = d[d[colonne].isin(choix)]
    return d


# ───────────────────────────── Barre latérale ─────────────────────────────
st.sidebar.markdown("## Portefeuille moto")
st.sidebar.caption("Analyse descriptive et machine learning")
page = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed", key="page")
st.sidebar.divider()

if page in PAGES_AVEC_FILTRES:
    barre_filtres()
    d = appliquer_filtres(base)
    st.sidebar.caption(f"**{ui.nombre(len(d))}** contrats sélectionnés sur {ui.nombre(len(base))}")
else:
    st.sidebar.info("Les filtres s'appliquent aux quatre premières pages. Les modèles de machine learning utilisent toute la base.")
    d = base

# ───────────────────────────── Contenu ─────────────────────────────
if page in PAGES_AVEC_FILTRES:
    if len(d) == 0:
        st.warning("Aucun contrat ne correspond aux filtres : élargissez la sélection ou cliquez sur « Réinitialiser les filtres ».")
    else:
        PAGES[page](d)
else:
    PAGES[page](d)  # pages de machine learning et page de méthode : elles utilisent toute la base
