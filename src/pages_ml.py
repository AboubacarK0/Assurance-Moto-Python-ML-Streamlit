"""Pages machine learning du dashboard : A (prime), B (moins de 30 ans), D (K-means).

Les valeurs par défaut des réglages sont celles du notebook 02 : on retrouve les mêmes résultats.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from src import modeles as M
from src.ui import (BLEU, COULEURS_FORMULE, COULEURS_SEGMENT, JAUNE, ORANGE, ROUGE, VERT, VIOLET, afficher, charger_base,
                    decimal, euros, nombre, note, pourcent, style, tableau)

LIBELLE_CATEGORIE = {"M": "Moto", "C": "Cyclo"}
NOMS_VARIABLES = {
    "age": "Âge", "pfco": "Puissance fiscale", "anciennete_contrat": "Ancienneté du contrat", "log_prime": "Prime (log)",
    "prime_par_puissance": "Prime par CV", "formule": "Formule", "usage": "Usage", "cateco": "Catégorie", "sexe": "Sexe",
    "profession": "Profession", "sitmat": "Situation familiale", "type_vehicule": "Type de véhicule",
}
CAT_OPTIONS = ["formule", "usage", "cateco", "sexe", "profession", "sitmat", "type_vehicule"]


def joli(nom):
    """Rend lisible un nom de colonne encodée : « type_vehicule_Trial » -> « Type de véhicule = Trial »."""
    if nom in NOMS_VARIABLES:
        return NOMS_VARIABLES[nom]
    for prefixe in sorted(CAT_OPTIONS, key=len, reverse=True):
        if nom.startswith(prefixe + "_"):
            valeur = nom[len(prefixe) + 1:]
            return f"{NOMS_VARIABLES[prefixe]} = {LIBELLE_CATEGORIE.get(valeur, valeur) if prefixe == 'cateco' else valeur}"
    return nom


def modalites(base, colonne):
    return base[colonne].value_counts().index.tolist()


def entete_ml(titre, legende, texte_note):
    st.title(titre)
    st.caption(legende)
    note(texte_note)
    st.caption("ℹ️ Les modèles sont entraînés sur **toute la base** : les filtres de la barre latérale ne s'appliquent pas aux pages de machine learning.")


# ═══════════════════════════ Piste A : prédire la prime ═══════════════════════════
@st.cache_data(show_spinner=False)
def entrainer_prime(num, cat, profondeur, feuille, test_size, graine, quantile):
    base = charger_base()
    d, seuil = M.retirer_valeurs_extremes(base, quantile)
    X = M.encoder(d, list(num), list(cat))
    y = d["log_prime"]
    X_train, X_test, y_train, y_test = M.separer_par_client(X, y, d["nusoc"], test_size, graine)
    lineaire = LinearRegression().fit(X_train, y_train)
    arbre = DecisionTreeRegressor(max_depth=profondeur, min_samples_leaf=feuille, random_state=graine).fit(X_train, y_train)
    pred = {"Régression linéaire": lineaire.predict(X_test), "Arbre de décision": arbre.predict(X_test)}
    resultats = pd.DataFrame({
        "Référence (moyenne)": M.evaluer_regression(y_test, np.full(len(y_test), y_train.mean())),
        **{nom: M.evaluer_regression(y_test, p) for nom, p in pred.items()},
    }).T
    courbe = []
    for p in range(1, 11):
        a = DecisionTreeRegressor(max_depth=p, min_samples_leaf=feuille, random_state=graine).fit(X_train, y_train)
        courbe.append({"profondeur": p, "R² entraînement": r2_score(y_train, a.predict(X_train)), "R² test": r2_score(y_test, a.predict(X_test))})
    effets = (np.exp(pd.Series(lineaire.coef_, index=X.columns)) - 1) * 100
    importances = pd.Series(arbre.feature_importances_, index=X.columns).sort_values(ascending=False)
    return dict(resultats=resultats, lineaire=lineaire, arbre=arbre, colonnes=list(X.columns), y_test=y_test, pred=pred, seuil=seuil,
                retirés=len(base) - len(d), n_train=len(X_train), n_test=len(X_test), courbe=pd.DataFrame(courbe), effets=effets,
                importances=importances, d_test=d.loc[X_test.index, ["nusoc", "formule", "type_vehicule", "prmaco"]])


def prime():
    entete_ml("🤖 Piste A · Prédire la prime", "Qu'est-ce qui fait varier le prix d'un contrat ? Régression linéaire et arbre de décision.",
              "**Comment lire cette page :** le modèle apprend sur 80 % des clients puis est noté sur les 20 % restants, qu'il n'a jamais vus. "
              "On le compare à un modèle « bête » qui prédit toujours la prime moyenne.")
    base = charger_base()
    with st.expander("⚙️ Réglages du modèle", expanded=False):
        c = st.columns(4)
        profondeur = c[0].slider("Profondeur de l'arbre", 1, 10, 4, key="a_prof")
        feuille = c[1].slider("Contrats minimum par feuille", 5, 60, 20, key="a_feuille")
        test = c[2].slider("Part de test (%)", 10, 40, 20, step=5, key="a_test") / 100
        graine = int(c[3].number_input("Graine aléatoire", 0, 999, 42, key="a_graine"))
        quantile = st.slider("Retirer les primes au-dessus du centile", 0.95, 1.0, 0.995, step=0.005, format="%.3f", key="a_quant")
        c = st.columns(2)
        num = c[0].multiselect("Variables numériques", M.PRIME_NUM, default=M.PRIME_NUM, format_func=NOMS_VARIABLES.get, key="a_num")
        cat = c[1].multiselect("Variables catégorielles", CAT_OPTIONS, default=M.PRIME_CAT, format_func=NOMS_VARIABLES.get, key="a_cat")
    if not (num or cat):
        st.warning("Choisissez au moins une variable.")
        return
    res = entrainer_prime(tuple(num), tuple(cat), profondeur, feuille, test, graine, quantile)
    r = res["resultats"]
    ref_, lin, arb = r.loc["Référence (moyenne)"], r.loc["Régression linéaire"], r.loc["Arbre de décision"]

    st.markdown("### Résultats sur les contrats de test")
    k = st.columns(3)
    for colonne, nom, ligne in zip(k, ["Référence (moyenne)", "Régression linéaire", "Arbre de décision"], [ref_, lin, arb]):
        with colonne:
            with st.container(border=True):
                st.markdown(f"**{nom}**")
                st.metric("R²", decimal(0.0 if abs(ligne["R²"]) < 0.005 else ligne["R²"], 2), None if nom.startswith("Réf") else f"{ligne['R²'] - ref_['R²']:+.2f} vs référence")
                st.metric("Erreur moyenne", euros(ligne["Erreur moyenne (€)"]),
                          None if nom.startswith("Réf") else f"{ligne['Erreur moyenne (€)'] - ref_['Erreur moyenne (€)']:+.0f} € vs référence", delta_color="inverse")
                st.metric("Erreur relative médiane", decimal(ligne["Erreur relative médiane (%)"], 0) + " %")
                if nom.startswith("Réf"):
                    st.caption("Toujours la prime moyenne : le score à battre.")
    meilleur = r.drop("Référence (moyenne)")["R²"].idxmax()
    note(f"**Lecture automatique :** le meilleur modèle est **{meilleur}** (R² = {decimal(r.loc[meilleur, 'R²'], 2)}, erreur moyenne "
         f"{euros(r.loc[meilleur, 'Erreur moyenne (€)'])} contre {euros(ref_['Erreur moyenne (€)'])} pour la simple moyenne). "
         f"Entraînement sur {nombre(res['n_train'])} contrats, test sur {nombre(res['n_test'])} ; {res['retirés']} primes extrêmes "
         f"(> {euros(res['seuil'])}) ont été retirées.", "ok")

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            nom = st.radio("Modèle", ["Régression linéaire", "Arbre de décision"], horizontal=True, key="a_modele")
            reel = np.exp(res["y_test"])
            prediction = np.exp(res["pred"][nom])
            fig = px.scatter(x=reel, y=prediction, opacity=0.55, color_discrete_sequence=[BLEU],
                             labels={"x": "Prime réelle (€)", "y": "Prime prédite (€)"})
            maxi = float(max(reel.max(), prediction.max()))
            fig.add_scatter(x=[0, maxi], y=[0, maxi], mode="lines", line=dict(color=ROUGE, dash="dash"), name="prédiction parfaite")
            afficher(style(fig, 360, legende=False, titre=f"{nom} : réel vs prédit (test)"))
    with b:
        with st.container(border=True):
            ecarts = pd.DataFrame({"Écart (prédit − réel, €)": prediction - reel})
            fig = px.histogram(ecarts, x="Écart (prédit − réel, €)", nbins=50, color_discrete_sequence=[JAUNE])
            fig.add_vline(x=0, line_dash="dash", line_color=ROUGE)
            fig.update_yaxes(title=None)
            afficher(style(fig, 360, legende=False, titre="Distribution des erreurs"))
            st.caption("Une erreur positive = prime surestimée ; négative = sous-estimée.")

    st.markdown("### Ce que le modèle a appris")
    t1, t2, t3 = st.tabs(["📈 Régression linéaire : effets", "🌳 Arbre de décision", "⚠️ Profondeur et surapprentissage"])
    with t1:
        n = st.slider("Nombre d'effets affichés (les plus forts)", 5, min(30, len(res["effets"])), min(15, len(res["effets"])), key="a_neffets")
        effets = res["effets"].reindex(res["effets"].abs().sort_values(ascending=False).head(n).index).sort_values()
        effets.index = [joli(i) for i in effets.index]
        fig = px.bar(effets, orientation="h", color=effets.gt(0).map({True: "hausse", False: "baisse"}),
                     color_discrete_map={"hausse": BLEU, "baisse": ROUGE}, labels={"value": "Effet sur la prime (%)", "index": ""})
        fig.update_layout(showlegend=False)
        afficher(style(fig, max(320, 26 * n + 60), legende=False, titre="Effet estimé sur la prime, à autres caractéristiques égales (%)"))
        st.caption("`exp(coefficient) − 1` : effet en pourcentage par rapport à la modalité de référence (la plus fréquente de chaque variable). "
                   "Ce sont des **associations** dans les données, pas des relations de cause à effet.")
    with t2:
        importances = res["importances"].head(10).sort_values()
        importances.index = [joli(i) for i in importances.index]
        fig = px.bar(importances, orientation="h", color_discrete_sequence=[VERT], labels={"value": "Importance", "index": ""})
        afficher(style(fig, 340, legende=False, titre="Variables les plus utilisées par l'arbre"))
        if st.toggle("Dessiner l'arbre (3 premiers niveaux)", value=False, key="a_dessin"):
            figure, ax = plt.subplots(figsize=(15, 6))
            plot_tree(res["arbre"], feature_names=res["colonnes"], max_depth=3, filled=True, rounded=True, fontsize=8, precision=2, ax=ax)
            st.pyplot(figure)
            plt.close(figure)
    with t3:
        courbe = res["courbe"].melt(id_vars="profondeur", var_name="score", value_name="R²")
        fig = px.line(courbe, x="profondeur", y="R²", color="score", markers=True, color_discrete_sequence=[JAUNE, BLEU])
        fig.add_hline(y=r.loc["Régression linéaire", "R²"], line_dash="dash", line_color=VERT, annotation_text="régression linéaire (test)")
        fig.add_vline(x=profondeur, line_dash="dot", line_color=VIOLET)
        afficher(style(fig, 360, titre="Score de l'arbre selon sa profondeur"))
        st.caption("Plus l'arbre est profond, plus il s'ajuste à l'entraînement (jaune) sans gagner autant sur le test (bleu) : c'est le surapprentissage.")

    st.markdown("### 🧮 Simulateur : estimer la prime d'un contrat")
    d_ref, _ = M.retirer_valeurs_extremes(base, quantile)
    c = st.columns(4)
    age = c[0].slider("Âge", 18, 90, 40, key="sa_age")
    pfco = c[1].slider("Puissance fiscale (CV)", 0, 16, 7, key="sa_pfco")
    anciennete = c[2].radio("Ancienneté du contrat", [1, 2], horizontal=True, format_func=lambda x: f"{x} an" + ("s" if x > 1 else ""), key="sa_anc")
    formule = c[3].selectbox("Formule", ["RC", "RCvol", "DTA", "RCHC"], key="sa_formule")
    c = st.columns(4)
    usage = c[0].selectbox("Usage", modalites(base, "usage"), key="sa_usage")
    categorie = c[1].selectbox("Catégorie", ["M", "C"], format_func=LIBELLE_CATEGORIE.get, key="sa_cat")
    sexe = c[2].selectbox("Sexe / type de client", ["homme", "femme", "société"], key="sa_sexe")
    vehicule = c[3].selectbox("Type de véhicule", modalites(base, "type_vehicule"), key="sa_vehicule")
    societe = sexe == "société"
    profession = "personne morale" if societe else "employé"
    situation = "STE" if societe else "NC"
    if "profession" in cat or "sitmat" in cat:
        c = st.columns(2)
        profession = c[0].selectbox("Profession", modalites(base, "profession"), index=modalites(base, "profession").index(profession), key="sa_prof")
        situation = c[1].selectbox("Situation familiale", modalites(base, "sitmat"), index=modalites(base, "sitmat").index(situation), key="sa_sit")
    ligne = dict(age=age, pfco=pfco, anciennete_contrat=anciennete, formule=formule, usage=usage, cateco=categorie, sexe=sexe,
                 profession=profession, sitmat=situation, type_vehicule=vehicule)
    x = M.encoder_une_ligne(d_ref, ligne, list(num), list(cat), res["colonnes"])
    p_lin, p_arb = float(np.exp(res["lineaire"].predict(x)[0])), float(np.exp(res["arbre"].predict(x)[0]))
    similaires = d_ref[(d_ref["formule"] == formule) & (d_ref["type_vehicule"] == vehicule)]
    k = st.columns(3)
    k[0].metric("Régression linéaire", euros(p_lin))
    k[1].metric("Arbre de décision", euros(p_arb))
    k[2].metric("Prime médiane des contrats similaires", euros(similaires["prmaco"].median()) if len(similaires) else "–",
                f"{len(similaires)} contrats même formule et même véhicule", delta_color="off")
    note(f"Une prime estimée est en moyenne fausse d'environ **{decimal(lin['Erreur relative médiane (%)'], 0)} %** (erreur relative médiane de la régression linéaire) : "
         "à lire comme un **ordre de grandeur**, pas comme un tarif.", "alerte")


# ═══════════════════════════ Piste B : repérer les moins de 30 ans ═══════════════════════════
@st.cache_data(show_spinner=False)
def entrainer_jeunes(num, cat, profondeur, feuille, test_size, graine, equilibrer):
    base = charger_base()
    part = base[base["type_client"] == "particulier"].copy()
    X = M.encoder(part, list(num), list(cat))
    y = part["moins_30"]
    X_train, X_test, y_train, y_test = M.separer_par_client(X, y, part["nusoc"], test_size, graine)
    num_present = [c for c in num if c in X.columns]
    X_train_s, X_test_s, echelle = (M.standardiser(X_train, X_test, num_present) if num_present else (X_train, X_test, None))
    poids = "balanced" if equilibrer else None
    logistique = LogisticRegression(class_weight=poids, max_iter=2000).fit(X_train_s, y_train)
    arbre = DecisionTreeClassifier(max_depth=profondeur, min_samples_leaf=feuille, class_weight=poids, random_state=graine).fit(X_train, y_train)
    probas = {"Régression logistique": logistique.predict_proba(X_test_s)[:, 1], "Arbre de décision": arbre.predict_proba(X_test)[:, 1]}
    reference = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict_proba(X_test)[:, 1]
    X_tous_s = X.copy()
    if echelle is not None:
        X_tous_s[num_present] = echelle.transform(X[num_present])
    scores_tous = {"Régression logistique": logistique.predict_proba(X_tous_s)[:, 1], "Arbre de décision": arbre.predict_proba(X)[:, 1]}
    return dict(logistique=logistique, arbre=arbre, echelle=echelle, num_present=num_present, colonnes=list(X.columns), probas=probas,
                y_test=y_test, reference=reference, scores_tous=scores_tous, n_test=len(y_test), jeunes_test=int(y_test.sum()),
                coefs=pd.Series(logistique.coef_[0], index=X.columns), importances=pd.Series(arbre.feature_importances_, index=X.columns))


@st.cache_data(show_spinner=False)
def validation_croisee(num, cat, profondeur, feuille, graine, equilibrer):
    base = charger_base()
    part = base[base["type_client"] == "particulier"]
    X = M.encoder(part, list(num), list(cat))
    y = part["moins_30"]
    poids = "balanced" if equilibrer else None
    sorties = {"Régression logistique": [], "Arbre de décision": []}
    for i_train, i_test in GroupKFold(5).split(X, y, part["nusoc"]):
        A, B = X.iloc[i_train], X.iloc[i_test]
        num_present = [c for c in num if c in X.columns]
        A_s, B_s = (M.standardiser(A, B, num_present)[:2] if num_present else (A, B))
        log = LogisticRegression(class_weight=poids, max_iter=2000).fit(A_s, y.iloc[i_train])
        arb = DecisionTreeClassifier(max_depth=profondeur, min_samples_leaf=feuille, class_weight=poids, random_state=graine).fit(A, y.iloc[i_train])
        sorties["Régression logistique"].append(M.evaluer_classification(y.iloc[i_test], log.predict_proba(B_s)[:, 1]))
        sorties["Arbre de décision"].append(M.evaluer_classification(y.iloc[i_test], arb.predict_proba(B)[:, 1]))
    lignes = {}
    for nom, liste in sorties.items():
        tab = pd.DataFrame(liste)[["AUC", "Précision", "Rappel", "F1"]]
        lignes[nom] = tab.mean().round(3).astype(str) + " ± " + tab.std().round(3).astype(str)
    return pd.DataFrame(lignes)


def jeunes():
    entete_ml("🤖 Piste B · Repérer les moins de 30 ans", "Quelles caractéristiques d'un contrat distinguent un jeune client ? Régression logistique et arbre de décision.",
              "**Trois choix :** la cible est « âge < 30 ans » ; on **n'utilise pas l'âge** comme variable (sinon le modèle triche) ; on ne garde que les **particuliers** "
              "(l'âge des sociétés est fictif). Les jeunes sont **rares** : il faut regarder précision et rappel, pas seulement l'exactitude.")
    base = charger_base()
    part = base[base["type_client"] == "particulier"]
    with st.expander("⚙️ Réglages du modèle", expanded=False):
        c = st.columns(4)
        profondeur = c[0].slider("Profondeur de l'arbre", 1, 10, 4, key="b_prof")
        feuille = c[1].slider("Contrats minimum par feuille", 5, 60, 20, key="b_feuille")
        test = c[2].slider("Part de test (%)", 10, 40, 20, step=5, key="b_test") / 100
        graine = int(c[3].number_input("Graine aléatoire", 0, 999, 42, key="b_graine"))
        equilibrer = st.checkbox("Compenser la rareté des jeunes (class_weight = « balanced »)", value=True, key="b_equil")
        c = st.columns(2)
        num = c[0].multiselect("Variables numériques", M.JEUNES_NUM, default=M.JEUNES_NUM, format_func=NOMS_VARIABLES.get, key="b_num")
        cat = c[1].multiselect("Variables catégorielles", CAT_OPTIONS, default=M.JEUNES_CAT, format_func=NOMS_VARIABLES.get, key="b_cat")
    if not (num or cat):
        st.warning("Choisissez au moins une variable.")
        return
    res = entrainer_jeunes(tuple(num), tuple(cat), profondeur, feuille, test, graine, equilibrer)

    c = st.columns([1.2, 2])
    nom = c[0].radio("Modèle", ["Régression logistique", "Arbre de décision"], horizontal=True, key="b_modele")
    seuil = c[1].slider("Seuil de décision : à partir de quel score annonce-t-on « moins de 30 ans » ?", 0.05, 0.95, 0.5, 0.05, key="b_seuil")
    proba = res["probas"][nom]
    r = M.evaluer_classification(res["y_test"], proba, seuil)
    rr = M.evaluer_classification(res["y_test"], res["reference"], 0.5)

    if equilibrer:
        st.caption(f"ℹ️ Comme on compense la rareté des jeunes ({pourcent(part['moins_30'].mean())} des contrats), le **score est volontairement gonflé** : "
                   "ce n'est pas une vraie probabilité. Il sert à **classer** les contrats, pas à mesurer un risque.")
    st.markdown("### Résultats sur les contrats de test")
    k = st.columns(5)
    k[0].metric("Exactitude", pourcent(r["Exactitude"]), f"{(r['Exactitude'] - rr['Exactitude']) * 100:+.1f} pt vs référence", delta_color="off")
    k[1].metric("Précision", pourcent(r["Précision"]), help="Parmi les contrats annoncés « moins de 30 ans », la part qui l'est vraiment.")
    k[2].metric("Rappel", pourcent(r["Rappel"]), help="Parmi les vrais moins de 30 ans, la part retrouvée par le modèle.")
    k[3].metric("F1", decimal(r["F1"], 2), help="Compromis entre précision et rappel.")
    k[4].metric("AUC", decimal(r["AUC"], 2), help="0,5 = hasard ; 1 = parfait. Ne dépend pas du seuil.")
    note(f"**Le piège de l'exactitude :** un modèle qui répond toujours « pas jeune » obtient **{pourcent(rr['Exactitude'])}** d'exactitude… et un rappel de 0 %. "
         f"Ici le jeu de test ne contient que **{res['jeunes_test']} jeunes** sur {nombre(res['n_test'])} contrats : les résultats sont fragiles (voir la validation croisée plus bas).", "alerte")

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            matrice = np.array([[r["VN"], r["FP"]], [r["FN"], r["VP"]]])
            fig = px.imshow(matrice, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                            x=["Prédit : 30 ans et +", "Prédit : - de 30 ans"], y=["Réel : 30 ans et +", "Réel : - de 30 ans"])
            fig.update_layout(coloraxis_showscale=False)
            afficher(style(fig, 340, legende=False, titre="Matrice de confusion"))
            st.caption(f"Le modèle annonce « moins de 30 ans » pour **{r['VP'] + r['FP']}** contrats et en retrouve **{r['VP']}** sur {res['jeunes_test']} jeunes.")
    with b:
        with st.container(border=True):
            fig = go.Figure()
            for modele, couleur in [("Régression logistique", BLEU), ("Arbre de décision", JAUNE)]:
                fpr, tpr, _ = roc_curve(res["y_test"], res["probas"][modele])
                fig.add_scatter(x=fpr, y=tpr, mode="lines", name=modele, line=dict(color=couleur, width=3 if modele == nom else 1.5))
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="hasard", line=dict(color=GRIS_ROC, dash="dash"))
            fig.add_scatter(x=[r["FP"] / max(r["FP"] + r["VN"], 1)], y=[r["VP"] / max(r["VP"] + r["FN"], 1)], mode="markers",
                            name="seuil choisi", marker=dict(color=ROUGE, size=12, symbol="diamond"))
            fig.update_xaxes(title="Fausses alertes (taux)")
            fig.update_yaxes(title="Jeunes retrouvés (rappel)")
            afficher(style(fig, 340, titre="Courbe ROC"))

    with st.container(border=True):
        seuils = np.round(np.arange(0.05, 0.96, 0.05), 2)
        balayage = pd.DataFrame([{"seuil": s, **{k_: v for k_, v in M.evaluer_classification(res["y_test"], proba, s).items() if k_ in ("Précision", "Rappel", "F1")}} for s in seuils])
        fig = px.line(balayage.melt(id_vars="seuil", var_name="mesure", value_name="valeur"), x="seuil", y="valeur", color="mesure", markers=True,
                      color_discrete_sequence=[BLEU, VERT, JAUNE])
        fig.add_vline(x=seuil, line_dash="dot", line_color=ROUGE)
        fig.update_yaxes(tickformat=".0%", title=None)
        afficher(style(fig, 330, titre="Précision, rappel et F1 selon le seuil"))
        st.caption("Relever le seuil rend le modèle plus exigeant : la **précision monte**, le **rappel baisse**. Le bon seuil dépend du coût d'une fausse alerte.")

    st.markdown("### Ce qui compte")
    t1, t2 = st.tabs(["📈 Régression logistique", "🌳 Arbre de décision"])
    with t1:
        n = st.slider("Nombre de variables affichées de chaque côté", 3, 12, 8, key="b_ncoefs")
        coefs = res["coefs"].sort_values()
        extremes = pd.concat([coefs.head(n), coefs.tail(n)])
        extremes.index = [joli(i) for i in extremes.index]
        fig = px.bar(extremes, orientation="h", color=extremes.gt(0).map({True: "vers moins de 30 ans", False: "vers plus de 30 ans"}),
                     color_discrete_map={"vers moins de 30 ans": BLEU, "vers plus de 30 ans": ROUGE}, labels={"value": "Coefficient", "index": ""})
        afficher(style(fig, max(340, 25 * 2 * n + 80), titre="Ce qui pousse vers « moins de 30 ans » (bleu) ou l'éloigne (rouge)"))
    with t2:
        imp = res["importances"].sort_values(ascending=False).head(10).sort_values()
        imp.index = [joli(i) for i in imp.index]
        fig = px.bar(imp, orientation="h", color_discrete_sequence=[VERT], labels={"value": "Importance", "index": ""})
        afficher(style(fig, 340, legende=False, titre="Variables les plus utiles à l'arbre"))

    with st.container(border=True):
        st.markdown("**Validation croisée (5 découpes, toujours par client)** : plus fiable que le seul jeu de test.")
        tableau(validation_croisee(tuple(num), tuple(cat), profondeur, feuille, graine, equilibrer))

    st.markdown("### 🧮 Simulateur : ce profil ressemble-t-il à un jeune ?")
    particuliers = part
    c = st.columns(4)
    formule = c[0].selectbox("Formule", ["RC", "RCvol", "DTA", "RCHC"], key="sb_formule")
    usage = c[1].selectbox("Usage", modalites(particuliers, "usage"), key="sb_usage")
    categorie = c[2].selectbox("Catégorie", ["M", "C"], format_func=LIBELLE_CATEGORIE.get, key="sb_cat")
    sexe = c[3].selectbox("Sexe", ["homme", "femme"], key="sb_sexe")
    c = st.columns(4)
    profession = c[0].selectbox("Profession", modalites(particuliers, "profession"), key="sb_prof")
    situation = c[1].selectbox("Situation familiale", modalites(particuliers, "sitmat"), key="sb_sit")
    vehicule = c[2].selectbox("Type de véhicule", modalites(particuliers, "type_vehicule"), key="sb_vehicule")
    anciennete = c[3].radio("Ancienneté du contrat", [1, 2], horizontal=True, format_func=lambda x: f"{x} an" + ("s" if x > 1 else ""), key="sb_anc")
    c = st.columns(2)
    pfco = c[0].slider("Puissance fiscale (CV)", 0, 16, 7, key="sb_pfco")
    prime_saisie = c[1].slider("Prime (€)", 50, 2000, 420, step=10, key="sb_prime")
    ligne = dict(pfco=pfco, log_prime=float(np.log(prime_saisie)), anciennete_contrat=anciennete, formule=formule, usage=usage, cateco=categorie,
                 sexe=sexe, profession=profession, sitmat=situation, type_vehicule=vehicule)
    x = M.encoder_une_ligne(particuliers, ligne, list(num), list(cat), res["colonnes"])
    if nom == "Régression logistique":
        if res["echelle"] is not None:
            x = x.copy()
            x[res["num_present"]] = res["echelle"].transform(x[res["num_present"]])
        p = float(res["logistique"].predict_proba(x)[0, 1])
    else:
        p = float(res["arbre"].predict_proba(x)[0, 1])
    rang = float((res["scores_tous"][nom] < p).mean())
    jauge = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": " %"}, title={"text": f"Score « moins de 30 ans » ({nom})"},
                                   gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=BLEU), threshold=dict(line=dict(color=ROUGE, width=4), value=seuil * 100))))
    jauge.update_layout(margin=dict(l=20, r=20, t=70, b=10), height=290, paper_bgcolor="rgba(0,0,0,0)", font=dict(size=13))
    g, h = st.columns([1, 1])
    with g:
        afficher(jauge)
    with h:
        verdict = "🟣 annoncé « moins de 30 ans »" if p >= seuil else "🔵 annoncé « 30 ans et plus »"
        st.metric("Décision au seuil choisi", verdict)
        st.metric("Rang de ce profil dans le portefeuille", f"plus élevé que {pourcent(rang, 0)} des contrats")
        st.caption(f"Part réelle de moins de 30 ans parmi les particuliers : {pourcent(part['moins_30'].mean())}. "
                   "Un score élevé signale un **profil proche de ceux des jeunes**, pas une certitude : "
                   "à utiliser pour **cibler un segment**, pas pour identifier un client.")


GRIS_ROC = "#8A94A6"


# ═══════════════════════════ Piste D : K-means ═══════════════════════════
@st.cache_data(show_spinner=False)
def segmenter(variables, k, avec_societes, graine):
    base = charger_base()
    donnees = base if avec_societes else base[base["type_client"] == "particulier"]
    donnees = donnees.reset_index(drop=True)
    X = M.preparer_kmeans(donnees, list(variables))
    modele = M.lancer_kmeans(X, k, graine)
    courbe = M.courbe_k(X, 8, graine)
    profil = M.profil_clusters(donnees, modele.labels_)
    moyennes_std = pd.DataFrame(X, columns=list(variables)).groupby(modele.labels_).mean()
    return dict(donnees=donnees.assign(segment=modele.labels_), courbe=courbe, profil=profil, moyennes_std=moyennes_std)


def nom_segment(ligne, prime_ref, puissance_ref):
    age = "Moins de 40 ans" if ligne["age_moyen"] < 40 else ("40–55 ans" if ligne["age_moyen"] < 55 else "Plus de 55 ans")
    prime_ = "prime élevée" if ligne["prime_mediane"] > prime_ref * 1.15 else ("petite prime" if ligne["prime_mediane"] < prime_ref * 0.85 else "prime moyenne")
    puissance = ("grosses cylindrées" if ligne["puissance_moyenne"] > puissance_ref * 1.3
                 else ("petites cylindrées" if ligne["puissance_moyenne"] < puissance_ref * 0.7 else "cylindrées moyennes"))
    return f"{age} · {prime_} · {puissance}"


def segments():
    entete_ml("🤖 Piste D · Segmenter les contrats (K-means)", "Quels groupes de contrats se ressemblent ? Le K-means n'a pas de cible : il range les contrats proches dans le même groupe.",
              "**Principe :** on standardise les variables (le K-means utilise des distances), on choisit le nombre de groupes **k**, puis on **décrit** chaque groupe. "
              "Le modèle ne sait pas nommer les groupes : le nom est une **lecture** des moyennes.")
    base = charger_base()
    with st.expander("⚙️ Réglages de la segmentation", expanded=True):
        c = st.columns([2, 1, 1, 1])
        variables = c[0].multiselect("Variables de la segmentation", ["age", "log_prime", "pfco", "anciennete_contrat"], default=M.KMEANS_VARIABLES,
                                     format_func=NOMS_VARIABLES.get, key="d_vars")
        k = c[1].slider("Nombre de segments k", 2, 8, 4, key="d_k")
        graine = int(c[2].number_input("Graine aléatoire", 0, 999, 42, key="d_graine"))
        avec_societes = c[3].checkbox("Inclure les sociétés", value=False, help="Leur âge est fictif (01/01/1950).", key="d_soc")
    if len(variables) < 2:
        st.warning("Choisissez au moins deux variables.")
        return
    res = segmenter(tuple(variables), k, avec_societes, graine)
    donnees, profil, courbe = res["donnees"], res["profil"], res["courbe"]
    prime_ref, puissance_ref = donnees["prmaco"].median(), donnees["pfco"].mean()
    profil["nom"] = profil.apply(lambda l: nom_segment(l, prime_ref, puissance_ref), axis=1)
    etiquettes = {i: f"Segment {i}" for i in profil.index}
    donnees["libellé"] = donnees["segment"].map(etiquettes)
    sil = float(courbe.loc[courbe["k"] == k, "silhouette"].iloc[0]) if k in courbe["k"].values else float("nan")

    st.markdown("### Combien de segments ?")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            fig = px.line(courbe, x="k", y="inertie", markers=True, color_discrete_sequence=[BLEU])
            fig.add_vline(x=k, line_dash="dot", line_color=ROUGE)
            fig.update_yaxes(title=None)
            afficher(style(fig, 280, legende=False, titre="Inertie (méthode du coude)"))
    with b:
        with st.container(border=True):
            fig = px.line(courbe, x="k", y="silhouette", markers=True, color_discrete_sequence=[JAUNE])
            fig.add_vline(x=k, line_dash="dot", line_color=ROUGE)
            fig.update_yaxes(title=None)
            afficher(style(fig, 280, legende=False, titre="Silhouette (plus haut = groupes mieux séparés)"))
    note(f"Avec **k = {k}** la silhouette vaut **{decimal(sil, 2)}**. Une silhouette autour de 0,3 indique des groupes qui **se chevauchent** : les contrats forment un nuage continu "
         "plus qu'un ensemble de groupes nets. Le choix de k reste en partie un **choix d'interprétation**.", "alerte")

    st.markdown("### Les segments")
    couleurs = {etiquettes[i]: COULEURS_SEGMENT[i % len(COULEURS_SEGMENT)] for i in etiquettes}
    legende = "".join(f"<div><span style='color:{couleurs[etiquettes[i]]}'>●</span> <b>{etiquettes[i]}</b> : {profil.loc[i, 'nom']}</div>" for i in profil.index)
    st.markdown(f"<div class='note'>{legende}</div>", unsafe_allow_html=True)
    ordre = [etiquettes[i] for i in sorted(etiquettes)]
    noms_axes = {"age": "Âge", "prmaco": "Prime (€)", "pfco": "Puissance fiscale", "anciennete_contrat": "Ancienneté (ans)"}
    a, b = st.columns([1.5, 1])
    with a:
        with st.container(border=True):
            c = st.columns(2)
            axe_x = c[0].selectbox("Axe horizontal", ["age", "pfco", "prmaco", "anciennete_contrat"], index=0, format_func=noms_axes.get, key="d_x")
            axe_y = c[1].selectbox("Axe vertical", ["prmaco", "pfco", "age", "anciennete_contrat"], index=0, format_func=noms_axes.get, key="d_y")
            fig = px.scatter(donnees, x=axe_x, y=axe_y, color="libellé", opacity=0.65, color_discrete_map=couleurs, category_orders={"libellé": ordre},
                             hover_data=["formule", "type_vehicule", "profession"], labels=noms_axes)
            if "prmaco" in (axe_x, axe_y):
                limite = float(donnees["prmaco"].quantile(0.99))
                fig.update_yaxes(range=[0, limite]) if axe_y == "prmaco" else fig.update_xaxes(range=[0, limite])
            afficher(style(fig, 420, titre="Contrats colorés par segment"))
    with b:
        with st.container(border=True):
            tailles = donnees["libellé"].value_counts().reindex(ordre).reset_index()
            tailles.columns = ["segment", "contrats"]
            fig = px.pie(tailles, names="segment", values="contrats", hole=0.5, color="segment", color_discrete_map=couleurs)
            fig.update_traces(textinfo="percent+label")
            afficher(style(fig, 485, legende=False, titre="Taille des segments"))

    with st.container(border=True):
        st.markdown("**Fiche d'identité des segments**")
        tab = profil[["nom", "contrats", "age_moyen", "prime_mediane", "puissance_moyenne", "part_moins_30", "part_cyclo", "formule", "type_vehicule"]].copy()
        tab.index = [f"Segment {i}" for i in tab.index]
        tab.columns = ["Lecture", "Contrats", "Âge moyen", "Prime médiane (€)", "Puissance moyenne", "Part < 30 ans", "Part cyclos", "Formule dominante", "Véhicule dominant"]
        tableau(tab.style.format({"Âge moyen": "{:.0f}", "Prime médiane (€)": "{:.0f}", "Puissance moyenne": "{:.1f}", "Part < 30 ans": "{:.0%}", "Part cyclos": "{:.0%}"}))

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            moyennes = res["moyennes_std"]
            fig = go.Figure()
            axes = [NOMS_VARIABLES[v] for v in moyennes.columns]
            for i in moyennes.index:
                valeurs = moyennes.loc[i].tolist()
                fig.add_trace(go.Scatterpolar(r=valeurs + valeurs[:1], theta=axes + axes[:1], fill="toself", name=f"Segment {i}",
                                              line=dict(color=COULEURS_SEGMENT[i % len(COULEURS_SEGMENT)]), opacity=0.6))
            fig.update_layout(polar=dict(radialaxis=dict(showticklabels=False)))
            afficher(style(fig, 360, titre="Profil des segments (écarts à la moyenne)"))
    with b:
        with st.container(border=True):
            jeunes_seg = profil["part_moins_30"].rename_axis("segment").reset_index()
            jeunes_seg["segment"] = "Segment " + jeunes_seg["segment"].astype(str)
            fig = px.bar(jeunes_seg, x="segment", y="part_moins_30", color="segment", color_discrete_map=couleurs, text_auto=".0%")
            fig.add_hline(y=donnees["moins_30"].mean(), line_dash="dash", line_color=JAUNE, annotation_text="moyenne du portefeuille", annotation_position="top left")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(tickformat=".0%", title=None)
            fig.update_xaxes(title=None)
            afficher(style(fig, 360, legende=False, titre="Part de moins de 30 ans dans chaque segment"))

    st.markdown("### Composition des segments")
    a, b, c = st.columns(3)
    for colonne, variable, titre, top in [(a, "formule", "Formules", None), (b, "type_vehicule", "Types de véhicules (top 6)", 6), (c, "profession", "Professions (top 5)", 5)]:
        with colonne:
            with st.container(border=True):
                sous = donnees
                if top:
                    sous = donnees[donnees[variable].isin(donnees[variable].value_counts().head(top).index)]
                part = pd.crosstab(sous["segment"], sous[variable], normalize="index").reset_index().melt(id_vars="segment", var_name=variable, value_name="part")
                part["segment"] = "Segment " + part["segment"].astype(str)
                fig = px.bar(part, x="part", y="segment", color=variable, orientation="h", barmode="stack",
                             color_discrete_map=COULEURS_FORMULE if variable == "formule" else None)
                fig.update_xaxes(tickformat=".0%", title=None)
                fig.update_yaxes(title=None, autorange="reversed")
                afficher(style(fig, 380, legende="bas", titre=titre))

    note("**Où sont les moins de 30 ans ?** Aucun segment n'est « jeune » à lui seul : les jeunes sont dispersés parmi les actifs, ce qui rejoint le constat de la piste B (difficile de les isoler).")
    st.download_button("⬇️ Télécharger les contrats avec leur segment (CSV)", donnees.drop(columns=["log_prime"]).to_csv(index=False).encode("utf-8"),
                       file_name="contrats_segments.csv", mime="text/csv")
