"""Pages descriptives du dashboard : vue d'ensemble, profils clients, primes, temps et territoire."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import referentiels as ref
from src.ui import (BLEU, COULEURS_CLIENT, COULEURS_FORMULE, COULEURS_TRANCHE, JAUNE, ORDRE_MOIS, ORDRE_SAISONS,
                    ORDRE_TRANCHES, ROUGE, VIOLET, afficher, cadre, carte_kpi, charger_geo, codes_geo, decimal, euros, nombre,
                    note, pourcent, style, tableau)

NOMS_DEPT = dict(ref.DEPARTEMENTS)
LIBELLE_CATEGORIE = {"M": "Moto", "C": "Cyclo"}


def par_mois(d, fonction):
    """Série mensuelle (index = 1er jour du mois) : fonction reçoit le groupby par mois."""
    groupes = d.groupby(d["date_souscription"].dt.to_period("M"))
    serie = fonction(groupes)
    serie.index = serie.index.to_timestamp()
    return serie


FOND_SOMBRE = {"version": 8, "name": "fond-sombre", "sources": {},
               "layers": [{"id": "fond", "type": "background", "paint": {"background-color": "#0F1419"}}]}
ECHELLE_CARTE = [[0, "#1B2638"], [0.15, "#1E3A6D"], [0.5, "#2F6FD6"], [1, "#9CCBFF"]]
MOIS_COURTS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def axe_mois_fr(fig, dates, pas=3):
    """Étiquettes de mois en français sur un axe de dates."""
    repères = list(pd.to_datetime(dates))[::pas]
    fig.update_xaxes(tickmode="array", tickvals=repères, ticktext=[f"{MOIS_COURTS[d.month - 1]} {d.year}" for d in repères], title=None)


def carte_departements(d, metrique="Nombre de contrats", hauteur=430):
    """Carte des départements. Le fond de carte est un fichier local (data/geo) : aucune connexion internet nécessaire."""
    agg = d.groupby("cdepso").agg(contrats=("nucon", "size"), clients=("nusoc", "nunique"),
                                  prime_moyenne=("prmaco", "mean")).reset_index()
    part = d[d["type_client"] == "particulier"].groupby("cdepso")["moins_30"].mean()
    agg["part_moins_30"] = agg["cdepso"].map(part)
    geo = charger_geo()
    lignes = []
    for r in agg.itertuples():
        for code in codes_geo(r.cdepso):
            lignes.append(dict(code=code, dept=NOMS_DEPT.get(r.cdepso, "?"), contrats=r.contrats,
                               prime_moyenne=r.prime_moyenne, part_moins_30=r.part_moins_30))
    carte = pd.DataFrame(lignes)
    # départements sans contrat : ils restent sur la carte, avec la valeur 0
    presents = set(carte["code"])
    manquants = [dict(code=f["properties"]["code"], dept=f["properties"]["nom"], contrats=0, prime_moyenne=np.nan,
                      part_moins_30=np.nan) for f in geo["features"] if f["properties"]["code"] not in presents]
    carte = pd.concat([carte, pd.DataFrame(manquants)], ignore_index=True)
    colonne = {"Nombre de contrats": "contrats", "Prime moyenne (€)": "prime_moyenne",
               "Part des moins de 30 ans": "part_moins_30"}[metrique]
    fabrique, cle_style = (px.choropleth_map, "map_style") if hasattr(px, "choropleth_map") else (px.choropleth_mapbox, "mapbox_style")
    fig = fabrique(carte, geojson=geo, locations="code", featureidkey="properties.code", color=colonne,
                   color_continuous_scale=ECHELLE_CARTE, hover_name="dept", center={"lat": 46.7, "lon": 2.6},
                   zoom=3.85 + 0.45 * (hauteur - 300) / 220, opacity=0.95,
                   hover_data={"code": False, "contrats": ":,.0f", "prime_moyenne": ":.0f", "part_moins_30": ":.1%"},
                   labels={"contrats": "Contrats", "prime_moyenne": "Prime moyenne (€)", "part_moins_30": "Moins de 30 ans"})
    fig.update_layout(**{cle_style: FOND_SOMBRE})
    fig.update_traces(marker_line_color="#0F1419", marker_line_width=0.6)
    fig.update_layout(coloraxis_colorbar=dict(title="", thickness=10, len=0.6, x=0.99), height=hauteur,
                      margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)")
    afficher(fig)
    outre_mer = int(agg.loc[agg["cdepso"] > 95, "contrats"].sum())
    if outre_mer:
        st.caption(f"Outre-mer : {nombre(outre_mer)} contrats (non représentés sur la carte).")


# ═══════════════════════════ 1. Vue d'ensemble ═══════════════════════════
def vue_ensemble(d):
    st.title("🏍️ Vue d'ensemble du portefeuille")
    st.caption("Reprend les indicateurs du tableau de bord Power BI, avec des filtres dans la barre latérale.")

    particuliers = d[d["type_client"] == "particulier"]
    colonnes = st.columns(6)
    carte_kpi(colonnes[0], "Nombre de contrats", nombre(len(d)), par_mois(d, lambda g: g.size()), BLEU, aide="souscriptions par mois")
    carte_kpi(colonnes[1], "Nombre de clients", nombre(d["nusoc"].nunique()), par_mois(d, lambda g: g["nusoc"].nunique()), BLEU, aide="clients distincts par mois")
    carte_kpi(colonnes[2], "Prime moyenne", euros(d["prmaco"].mean(), 1), par_mois(d, lambda g: g["prmaco"].mean()), ROUGE, aide=f"médiane : {euros(d['prmaco'].median())}")
    carte_kpi(colonnes[3], "Prime moyenne par CV", euros(d["prime_par_puissance"].mean(), 1), par_mois(d, lambda g: g["prime_par_puissance"].mean()), ROUGE, aide="prime ÷ puissance")
    if len(particuliers):
        carte_kpi(colonnes[4], "Moins de 30 ans", pourcent(particuliers["moins_30"].mean()), par_mois(particuliers, lambda g: g["moins_30"].mean()), VIOLET, aide="des particuliers")
        carte_kpi(colonnes[5], "Âge moyen", f"{decimal(particuliers['age'].mean(), 1)} ans", par_mois(particuliers, lambda g: g["age"].mean()), VIOLET, aide="particuliers uniquement")
    else:
        carte_kpi(colonnes[4], "Moins de 30 ans", "–", None, aide="aucun particulier")
        carte_kpi(colonnes[5], "Âge moyen", "–", None, aide="aucun particulier")

    a, b, c = st.columns([1.05, 0.95, 1.5])
    with a:
        with cadre(470):
            tranches = d.groupby(["tr_age", "type_client"]).size().reset_index(name="contrats")
            fig = px.bar(tranches, y="tr_age", x="contrats", color="type_client", orientation="h", text_auto=True,
                         color_discrete_map=COULEURS_CLIENT, category_orders={"tr_age": ORDRE_TRANCHES})
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_xaxes(title=None)
            afficher(style(fig, 330, titre="Contrats par tranche d'âge"))
            n_soc = int(((d["tr_age"] == "65 et +") & (d["type_client"] == "société")).sum())
            if n_soc:
                st.caption(f"⚠️ {nombre(n_soc)} sociétés ont un âge fictif (01/01/1950 → 75 ans) : elles gonflent « 65 et + ».")
    with b:
        with cadre(470):
            formules = d["formule"].value_counts().reset_index()
            formules.columns = ["formule", "contrats"]
            fig = px.pie(formules, names="formule", values="contrats", hole=0.55, color="formule", color_discrete_map=COULEURS_FORMULE)
            fig.update_traces(textinfo="label+percent", textposition="outside", sort=False)
            afficher(style(fig, 400, legende=False, titre="Répartition par formule"))
    with c:
        with cadre(470):
            st.markdown("**Répartition par département**")
            metrique = st.radio("Indicateur", ["Nombre de contrats", "Prime moyenne (€)", "Part des moins de 30 ans"],
                                horizontal=True, label_visibility="collapsed", key="carte_ensemble")
            carte_departements(d, metrique, 360)

    g, h = st.columns([2.1, 1])
    with g:
        with st.container(border=True):
            evolution = d.groupby(d["date_souscription"].dt.to_period("M")).size().rename("contrats").reset_index()
            evolution["mois"] = evolution["date_souscription"].dt.to_timestamp()
            fig = px.area(evolution, x="mois", y="contrats", markers=True)
            fig.update_traces(line_color=BLEU, fillcolor="rgba(59,130,246,0.30)")
            if len(evolution) <= 26:
                fig.update_traces(mode="lines+markers+text", text=evolution["contrats"], textposition="top center")
            axe_mois_fr(fig, evolution["mois"])
            fig.update_yaxes(title=None)
            afficher(style(fig, 330, legende=False, titre="Évolution du nombre de souscriptions"))
    with h:
        with st.container(border=True):
            st.markdown("**Contrats par sexe**")
            sexes = d.groupby("sexe").size().rename("Contrats").reset_index().sort_values("Contrats", ascending=False)
            tableau(sexes.rename(columns={"sexe": "Sexe"}), hide_index=True)
            st.markdown("**Top 5 des départements**")
            top = d.groupby("dept").size().rename("Contrats").reset_index().sort_values("Contrats", ascending=False).head(5)
            tableau(top.rename(columns={"dept": "Département"}), hide_index=True)


# ═══════════════════════════ 2. Profils clients ═══════════════════════════
def profils(d):
    st.title("👥 Profils des clients")
    st.caption("Qui sont les clients et que souscrivent-ils ? La partie « âge » ne porte que sur les particuliers.")
    particuliers = d[d["type_client"] == "particulier"]

    a, b, c = st.columns(3)
    with a:
        with st.container(border=True):
            if len(particuliers):
                fig = px.histogram(particuliers, x="age", nbins=40, color_discrete_sequence=[BLEU])
                fig.add_vline(x=particuliers["age"].median(), line_dash="dash", line_color=JAUNE,
                              annotation_text=f"médiane {particuliers['age'].median():.0f} ans", annotation_position="top right")
                fig.add_vline(x=30, line_dash="dot", line_color=VIOLET)
                fig.update_xaxes(title="Âge")
                fig.update_yaxes(title=None)
                afficher(style(fig, 320, legende=False, titre="Âge des particuliers"))
            else:
                st.info("Aucun particulier dans la sélection.")
    with b:
        with st.container(border=True):
            croise = d.groupby(["sexe", "tr_age"]).size().reset_index(name="contrats")
            fig = px.bar(croise, x="sexe", y="contrats", color="tr_age", color_discrete_map=COULEURS_TRANCHE,
                         category_orders={"tr_age": ORDRE_TRANCHES})
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            afficher(style(fig, 320, titre="Sexe et tranche d'âge"))
    with c:
        with st.container(border=True):
            prof = d["profession"].value_counts().head(10).reset_index()
            prof.columns = ["profession", "contrats"]
            fig = px.bar(prof, y="profession", x="contrats", orientation="h", color_discrete_sequence=[JAUNE], text_auto=True)
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_xaxes(title=None)
            afficher(style(fig, 320, legende=False, titre="Professions (top 10)"))

    a, b, c = st.columns(3)
    with a:
        with st.container(border=True):
            cat = d["cateco"].map(LIBELLE_CATEGORIE).value_counts().reset_index()
            cat.columns = ["catégorie", "contrats"]
            fig = px.pie(cat, names="catégorie", values="contrats", hole=0.55, color_discrete_sequence=[BLEU, ROUGE])
            fig.update_traces(textinfo="percent+label")
            afficher(style(fig, 300, legende=False, titre="Moto ou cyclo"))
    with b:
        with st.container(border=True):
            usage = d["usage"].value_counts().reset_index()
            usage.columns = ["usage", "contrats"]
            fig = px.bar(usage, y="usage", x="contrats", orientation="h", color_discrete_sequence=[VIOLET], text_auto=True)
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_xaxes(title=None)
            afficher(style(fig, 300, legende=False, titre="Usage du véhicule"))
    with c:
        with st.container(border=True):
            vehicule = d["type_vehicule"].value_counts().head(10).reset_index()
            vehicule.columns = ["type", "contrats"]
            fig = px.bar(vehicule, y="type", x="contrats", orientation="h", color_discrete_sequence=[ROUGE], text_auto=True)
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_xaxes(title=None)
            afficher(style(fig, 300, legende=False, titre="Types de véhicules (top 10)"))

    st.markdown("### 🎯 Focus : les moins de 30 ans")
    jeunes = particuliers[particuliers["moins_30"] == 1]
    autres = particuliers[particuliers["moins_30"] == 0]
    if len(jeunes) == 0 or len(autres) == 0:
        note("La sélection ne contient pas à la fois des moins de 30 ans et des particuliers plus âgés : élargissez les filtres.", "alerte")
        return
    k = st.columns(5)
    k[0].metric("Contrats de moins de 30 ans", nombre(len(jeunes)))
    k[0].caption(f"{pourcent(len(jeunes) / len(particuliers))} des particuliers")
    k[1].metric("Clients concernés", nombre(jeunes["nusoc"].nunique()))
    k[1].caption("clients distincts")
    k[2].metric("Prime moyenne", euros(jeunes["prmaco"].mean()))
    k[2].caption(f"autres particuliers : {euros(autres['prmaco'].mean())}")
    k[3].metric("Puissance moyenne", decimal(jeunes["pfco"].mean(), 1))
    k[3].caption(f"autres particuliers : {decimal(autres['pfco'].mean(), 1)}")
    k[4].metric("Part de cyclos", pourcent((jeunes["cateco"] == "C").mean()))
    k[4].caption(f"autres particuliers : {pourcent((autres['cateco'] == 'C').mean())}")

    def comparer(colonne, nom, top=None):
        sous = particuliers.assign(groupe=np.where(particuliers["moins_30"] == 1, "Moins de 30 ans", "30 ans et plus"))
        if top:
            gardes = sous[colonne].value_counts().head(top).index
            sous = sous[sous[colonne].isin(gardes)]
        part = pd.crosstab(sous[colonne], sous["groupe"], normalize="columns").reset_index().melt(id_vars=colonne, var_name="groupe", value_name="part")
        fig = px.bar(part, x="part", y=colonne, color="groupe", barmode="group", orientation="h",
                     color_discrete_map={"Moins de 30 ans": VIOLET, "30 ans et plus": BLEU})
        fig.update_xaxes(tickformat=".0%", title=None)
        fig.update_yaxes(title=None, autorange="reversed")
        return style(fig, 340, titre=nom)

    a, b, c = st.columns(3)
    with a:
        with st.container(border=True):
            afficher(comparer("formule", "Formules souscrites"))
    with b:
        with st.container(border=True):
            afficher(comparer("type_vehicule", "Types de véhicules (top 8)", top=8))
    with c:
        with st.container(border=True):
            afficher(comparer("profession", "Professions (top 6)", top=6))
    note("Lecture : chaque barre indique la **part du groupe** (et non le nombre de contrats) : on compare la composition des "
         "moins de 30 ans à celle des autres particuliers.")


# ═══════════════════════════ 3. Primes et garanties ═══════════════════════════
def primes(d):
    st.title("💶 Primes et garanties")
    st.caption("Comment la prime varie-t-elle selon la formule, la puissance, l'âge et le véhicule ?")
    seuil = d["prmaco"].quantile(0.995)
    o1, o2, o3 = st.columns(3)
    masquer = o1.toggle("Masquer les primes extrêmes (> 99,5ᵉ centile)", value=True)
    echelle_log = o2.toggle("Échelle logarithmique", value=False)
    classes = o3.slider("Nombre de classes (histogramme)", 10, 80, 40)
    dd = d[d["prmaco"] <= seuil] if masquer else d

    k = st.columns(5)
    k[0].metric("Prime moyenne", euros(dd["prmaco"].mean()))
    k[1].metric("Prime médiane", euros(dd["prmaco"].median()))
    k[2].metric("Prime minimale", euros(dd["prmaco"].min()))
    k[3].metric("Prime maximale", euros(dd["prmaco"].max()))
    k[4].metric("Prime moyenne par CV", euros(dd["prime_par_puissance"].mean(), 1))

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            fig = px.histogram(dd, x="prmaco", nbins=classes, color="formule", color_discrete_map=COULEURS_FORMULE, log_x=echelle_log)
            fig.update_xaxes(title="Prime (€)")
            fig.update_yaxes(title=None)
            afficher(style(fig, 340, titre="Distribution des primes"))
    with b:
        with st.container(border=True):
            ordre = dd.groupby("formule")["prmaco"].median().sort_values().index.tolist()
            fig = px.box(dd, x="formule", y="prmaco", color="formule", color_discrete_map=COULEURS_FORMULE, log_y=echelle_log,
                         category_orders={"formule": ordre})
            fig.update_xaxes(title=None)
            fig.update_yaxes(title="Prime (€)")
            afficher(style(fig, 340, legende=False, titre="Prime selon la formule"))

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            fig = px.scatter(dd, x="pfco", y="prmaco", color="formule", color_discrete_map=COULEURS_FORMULE, opacity=0.6,
                             hover_data=["type_vehicule", "age", "usage"], log_y=echelle_log)
            fig.update_xaxes(title="Puissance fiscale (CV)")
            fig.update_yaxes(title="Prime (€)")
            afficher(style(fig, 360, titre="Prime et puissance fiscale"))
    with b:
        with st.container(border=True):
            tab = dd.pivot_table(index="tr_age", columns="formule", values="prmaco", aggfunc="mean").reindex(ORDRE_TRANCHES)
            fig = px.imshow(tab, text_auto=".0f", color_continuous_scale="Blues", aspect="auto", labels=dict(color="Prime (€)"))
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            afficher(style(fig, 360, legende=False, titre="Prime moyenne : tranche d'âge × formule"))
            st.caption("Attention : la tranche « 65 et + » contient surtout des sociétés (âge fictif).")

    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        minimum = c1.slider("Contrats minimum par type de véhicule", 1, 60, 15)
        stats = dd.groupby("type_vehicule").agg(contrats=("nucon", "size"), prime_mediane=("prmaco", "median")).reset_index()
        stats = stats[stats["contrats"] >= minimum].sort_values("prime_mediane")
        fig = px.bar(stats, x="prime_mediane", y="type_vehicule", orientation="h", color="contrats", color_continuous_scale="Blues",
                     hover_data=["contrats"], text=stats["prime_mediane"].round(0))
        fig.update_xaxes(title="Prime médiane (€)")
        fig.update_yaxes(title=None)
        with c2:
            afficher(style(fig, max(300, 26 * len(stats) + 80), legende=False, titre="Prime médiane par type de véhicule"))


# ═══════════════════════════ 4. Temps et territoire ═══════════════════════════
def temps_territoire(d):
    st.title("🗺️ Temps et territoire")
    st.caption("Quand souscrit-on, et où ?")

    a, b = st.columns([2, 1])
    with a:
        with st.container(border=True):
            mensuel = d.groupby(["acreco", "mois_num", "mois_nom"]).size().reset_index(name="contrats").sort_values(["acreco", "mois_num"])
            mensuel["année"] = mensuel["acreco"].astype(str)
            fig = px.line(mensuel, x="mois_nom", y="contrats", color="année", markers=True, category_orders={"mois_nom": ORDRE_MOIS},
                          color_discrete_sequence=[BLEU, JAUNE, ROUGE, VIOLET])
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            afficher(style(fig, 340, titre="Souscriptions par mois, année par année"))
    with b:
        with st.container(border=True):
            saisons = d.groupby("saison").size().reindex(ORDRE_SAISONS).fillna(0).reset_index(name="contrats")
            fig = px.bar(saisons, x="saison", y="contrats", color="saison", text_auto=True,
                         color_discrete_sequence=["#34B27B", JAUNE, ORANGE_AUTOMNE, BLEU])
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            afficher(style(fig, 340, legende=False, titre="Saisonnalité"))

    a, b = st.columns([1, 2])
    with a:
        with st.container(border=True):
            trimestres = d.groupby(["acreco", "trimestre"]).size().reset_index(name="contrats")
            trimestres["année"] = trimestres["acreco"].astype(str)
            fig = px.bar(trimestres, x="trimestre", y="contrats", color="année", barmode="group", text_auto=True,
                         color_discrete_sequence=[BLEU, JAUNE])
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            afficher(style(fig, 360, titre="Trimestres"))
    with b:
        with st.container(border=True):
            tendance = d.groupby(["mois_num", "mois_nom"]).agg(prime=("prmaco", "mean"), contrats=("nucon", "size")).reset_index()
            fig = go.Figure()
            fig.add_bar(x=tendance["mois_nom"], y=tendance["contrats"], name="Contrats", marker_color=BLEU, opacity=0.7)
            fig.add_scatter(x=tendance["mois_nom"], y=tendance["prime"], name="Prime moyenne (€)", yaxis="y2", mode="lines+markers",
                            line=dict(color=JAUNE, width=3))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
            fig.update_xaxes(categoryorder="array", categoryarray=ORDRE_MOIS)
            afficher(style(fig, 360, titre="Volume et prime moyenne selon le mois de l'année"))

    st.markdown("### Carte des départements")
    metrique = st.radio("Indicateur affiché sur la carte", ["Nombre de contrats", "Prime moyenne (€)", "Part des moins de 30 ans"], horizontal=True, key="carte_territoire")
    a, b = st.columns([1, 1.1])
    with a:
        with st.container(border=True):
            carte_departements(d, metrique, 560)
    with b:
        with st.container(border=True):
            dep = d.groupby("dept").agg(Contrats=("nucon", "size"), Prime_moyenne=("prmaco", "mean")).reset_index()
            jeunes = d[d["type_client"] == "particulier"].groupby("dept")["moins_30"].mean()
            dep["< 30 ans (%)"] = dep["dept"].map(jeunes) * 100
            dep = dep.rename(columns={"dept": "Département", "Prime_moyenne": "Prime moy. (€)"}).sort_values("Contrats", ascending=False)
            tableau(dep, hide_index=True, height=560, column_config={
                "Contrats": st.column_config.ProgressColumn("Contrats", min_value=0, max_value=int(dep["Contrats"].max()), format="%d"),
                "Prime moy. (€)": st.column_config.NumberColumn(format="%.0f €"),
                "< 30 ans (%)": st.column_config.NumberColumn(format="%.1f"),
            })


ORANGE_AUTOMNE = "#E8743B"
