"""Aides communes au dashboard : formats français, style des graphiques, cartes d'indicateurs."""
import itertools
import json
import re
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from src import modeles as M
from src import referentiels as ref

RACINE = Path(__file__).resolve().parent.parent

# Palette inspirée du tableau de bord Power BI
BLEU, JAUNE, ROUGE, VIOLET, ORANGE, VERT, GRIS = "#3B82F6", "#E5C73D", "#DC4B5B", "#7C5CBF", "#E8743B", "#34B27B", "#8A94A6"
COULEURS_FORMULE = {"RC": "#3B9DFF", "DTA": "#2748B8", "RCvol": ORANGE, "RCHC": VIOLET}
COULEURS_TRANCHE = {"- de 30": VIOLET, "30-50": JAUNE, "51 - 64": "#1D6FCB", "65 et +": ROUGE}
COULEURS_CLIENT = {"particulier": BLEU, "société": JAUNE}
COULEURS_SEGMENT = [BLEU, JAUNE, ROUGE, VIOLET, ORANGE, VERT, "#9CA3AF", "#F472B6"]
ORDRE_TRANCHES = ["- de 30", "30-50", "51 - 64", "65 et +"]
ORDRE_MOIS = [ref.MOIS[i] for i in range(1, 13)]
ORDRE_SAISONS = ["Printemps", "Été", "Automne", "Hiver"]

_compteur = itertools.count()


def reinitialiser_cles():
    """À appeler en début de script : les graphiques reçoivent des clés stables d'un rafraîchissement à l'autre."""
    global _compteur
    _compteur = itertools.count()


# ---------------------------------------------------------------------------
# Formats français
# ---------------------------------------------------------------------------
def decimal(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def nombre(n):
    return decimal(n, 0)


def euros(x, d=0):
    return decimal(x, d) + " €"


def pourcent(x, d=1):
    """x est une proportion (0,073 -> 7,3 %)."""
    return decimal(x * 100, d) + " %"


# ---------------------------------------------------------------------------
# Données (mises en cache)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def charger_base():
    return M.charger_base(str(RACINE / "data" / "processed" / "base_finale.csv"))


@st.cache_data(show_spinner=False)
def charger_geo():
    with open(RACINE / "data" / "geo" / "departements.geojson", encoding="utf-8") as f:
        return json.load(f)


def codes_geo(cdepso):
    """Code du département dans le fond de carte (la Corse = 2A + 2B ; l'Outre-mer n'est pas dessiné)."""
    if cdepso == 20:
        return ["2A", "2B"]
    return [f"{int(cdepso):02d}"] if cdepso <= 95 else []


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------
def style(fig, hauteur=330, legende=True, titre=None):
    """legende : True (au-dessus du graphique), "bas" (sous le graphique) ou False."""
    en_haut = legende is True
    haut = (84 if en_haut else 46) if titre else (40 if en_haut else 14)
    position = dict(yanchor="bottom", y=1.0) if legende != "bas" else dict(yanchor="top", y=-0.18)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=hauteur, margin=dict(l=8, r=8, t=haut, b=80 if legende == "bas" else 8), font=dict(size=13),
        showlegend=bool(legende), legend=dict(orientation="h", xanchor="left", x=0, title_text="", **position),
        title=dict(text=titre, font=dict(size=16), x=0.0, xanchor="left") if titre else None,
    )
    return fig


def afficher(fig):
    """Affiche un graphique plotly (compatible avec les anciennes et nouvelles versions de Streamlit)."""
    cle = f"graphique_{next(_compteur)}"
    config = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", key=cle, config=config)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=cle, config=config)


def tableau(donnees, **options):
    try:
        st.dataframe(donnees, width="stretch", **options)
    except TypeError:
        st.dataframe(donnees, use_container_width=True, **options)


def _html(texte):
    """Les notes sont écrites en Markdown simple (**gras**, `code`) puis converties en HTML."""
    texte = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", texte)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", texte)


def note(texte, genre="info"):
    couleur = {"info": BLEU, "alerte": JAUNE, "ok": VERT, "erreur": ROUGE}[genre]
    st.markdown(f"<div class='note' style='border-left-color:{couleur}'>{_html(texte)}</div>", unsafe_allow_html=True)


def cadre(hauteur=None):
    """Cadre arrondi ; hauteur fixe si la version de Streamlit le permet (pour aligner des cartes côte à côte)."""
    try:
        return st.container(border=True, height=hauteur) if hauteur else st.container(border=True)
    except TypeError:
        return st.container(border=True)


def sparkline(serie, couleur=BLEU):
    fig = go.Figure(go.Scatter(x=serie.index, y=serie.values, mode="lines", line=dict(color=couleur, width=2),
                               fill="tozeroy", fillcolor="rgba(59,130,246,0.15)", hoverinfo="skip"))
    fig.update_layout(height=52, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False)
    return fig


def carte_kpi(colonne, titre, valeur, serie=None, couleur=BLEU, aide=None):
    """Carte d'indicateur (valeur + courbe d'évolution), comme dans le Power BI."""
    with colonne:
        with cadre(172):
            st.markdown(f"<div class='kpi-label'>{titre}</div><div class='kpi-valeur'>{valeur}</div>", unsafe_allow_html=True)
            if serie is not None and len(serie) > 1:
                afficher(sparkline(serie, couleur))
            else:
                st.markdown("<div style='height:52px'></div>", unsafe_allow_html=True)
            st.caption(aide or "\u00a0")
