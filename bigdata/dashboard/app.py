"""Tableau de bord du projet : segmentation des lésions d'AVC avec Spark.

Lancement (depuis bigdata/, venv activé) : streamlit run dashboard/app.py

Le tableau de bord ne relance aucun calcul Spark : il relit les sorties des scripts (reports/, logs/,
models/). Seule la page « Segmentation » lit en plus les features déjà calculées d'un patient de test
(data/features/test) et une coupe de son IRM, puis applique le modèle sauvegardé avec numpy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Patch

PROJET = Path(__file__).resolve().parents[1]
if str(PROJET) not in sys.path:
    sys.path.insert(0, str(PROJET))
from src import config   # chemins seulement : aucune session Spark n'est créée

from segmentation import ModeleLocal, coupe, lire_features, axe_haut_bas

REPORTS, LOGS, MODELS, FIGURES = config.REPORTS_DIR, config.LOGS_DIR, config.MODELS_DIR, config.FIGURES_DIR
BLEU, ORANGE, GRIS, VERT = "#2f6b9a", "#d9822b", "#9aa5b1", "#3f8f5a"
NOMS_SEUILS = {"0.5": "0,5", "corrige": "corrigé", "hors_pli": "hors pli"}
COULEURS_MODELES = alt.Scale(domain=["LogisticRegression", "RandomForest", "GBT"], range=[GRIS, ORANGE, BLEU])

st.set_page_config(page_title="AVC · Spark : tableau de bord", page_icon="🧠", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.stApp h1 {font-size: 2rem !important; font-weight: 650 !important;}
.stApp h2 {font-size: 1.35rem !important; font-weight: 600 !important; padding-top: 1.4rem !important;}
.stApp h3 {font-size: 1.08rem !important; font-weight: 600 !important;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
</style>""", unsafe_allow_html=True)


# --- Outils -------------------------------------------------------------------------------------------
def fr(x: float, d: int = 0) -> str:
    """Nombre au format français : espace pour les milliers, virgule décimale."""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    return fr(x, d) + " %"


@st.cache_data
def csv(nom: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / nom)


@st.cache_data
def json_rapport(chemin: str) -> dict:
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


@st.cache_data
def jsonl(chemin: str) -> pd.DataFrame:
    p = Path(chemin)
    return pd.read_json(p, lines=True) if p.exists() and p.stat().st_size else pd.DataFrame()


def source(*fichiers: str) -> None:
    st.caption("Source : " + ", ".join(f"`{f}`" for f in fichiers))


def barres(df: pd.DataFrame, x: str, y: str, titre_x: str, titre_y: str, couleur=None, tri=None,
           hauteur: int = 260, decimales: int = 2, tooltip=None) -> alt.Chart:
    """Barres horizontales sobres, avec la valeur au bout de chaque barre."""
    enc_couleur = couleur if couleur is not None else alt.value(BLEU)
    df = df.assign(_valeur=df[x].map(lambda v: fr(v, decimales)))
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=tri, title=titre_y, axis=alt.Axis(labelLimit=320)),
        x=alt.X(f"{x}:Q", title=titre_x))
    barre = base.mark_bar(size=16).encode(color=enc_couleur, tooltip=tooltip or [y, x])
    texte = base.mark_text(align="left", dx=4, color="#444").encode(text="_valeur:N")
    return (barre + texte).properties(height=hauteur)


def figure_png(nom: str, legende: str) -> None:
    chemin = FIGURES / nom
    if chemin.exists():
        st.image(str(chemin), caption=legende, width="stretch")


# --- Page 1 : vue d'ensemble --------------------------------------------------------------------------
def page_vue_ensemble() -> None:
    st.title("Segmentation des lésions d'AVC avec Spark")
    st.write("À partir des IRM T1 et des masques du jeu **ATLAS v3**, Spark construit une table de blocs "
             "d'environ 2 mm, calcule des features de voisinage et de symétrie, puis des modèles Spark ML "
             "disent, bloc par bloc, « lésion ou pas ». Le meilleur modèle segmente ensuite en continu des IRM "
             "jamais vues (Structured Streaming).")

    expl = json_rapport(str(REPORTS / "exploration_resume.json"))
    meta = json_rapport(str(MODELS / "meilleur_modele.json"))
    controle = csv("controle_lesions_ingestion.csv")
    centres = csv("exploration_centres.csv")
    seg = csv("streaming_segmentations.csv")
    t = meta["metriques_test"]

    c = st.columns(6)
    c[0].metric("Patients", fr(len(controle)), f"{len(centres)} centres", delta_color="off", delta_arrow="off")
    c[1].metric("Blocs de ~2 mm", fr(expl["n_blocs"]), f"{fr(expl['n_blocs_lesion'])} de lésion", delta_color="off", delta_arrow="off")
    c[2].metric("Part de lésion", pct(expl["pct_lesion"], 2), f"{fr(expl['ratio_sain_lesion'])} sains pour 1",
                delta_color="off", delta_arrow="off")
    c[3].metric("Dice sur le test", fr(t["dice"], 3),
                f"moyen par patient {fr(t['dice_moyen_patient'], 3)}", delta_color="off", delta_arrow="off")
    c[4].metric("AUC ROC test", fr(t["auc_roc"], 3), f"AUC PR {fr(t['auc_pr'], 3)}", delta_color="off", delta_arrow="off")
    c[5].metric("Streaming", f"{len(seg)} IRM", f"Dice moyen {fr(seg.dice.mean(), 2)}", delta_color="off", delta_arrow="off")

    st.header("Le pipeline")
    st.graphviz_chart("""
digraph {
  rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
  node [shape=box, style="rounded,filled", fillcolor="#eef3f8", color="#2f6b9a", fontname="Helvetica", fontsize=13, margin="0.18,0.08"];
  edge [color="#7a8794"];
  atlas [label="ATLAS v3\\n1 453 sujets, 55 centres\\n(NIfTI, lus sur place)", fillcolor="#f4f4f4", color="#9aa5b1"];
  donnees [label="donnees.py\\n40 patients (graine 42)"];
  ingestion [label="ingestion.py\\nmapInPandas + nibabel\\nblocs ~2 mm, Parquet"];
  exploration [label="exploration.py\\nSpark SQL"];
  features [label="features.py\\nz-score, fenêtres,\\nsymétrie (cache)\\ndécoupage par patient", fillcolor="#fdf1e6", color="#d9822b"];
  modeles [label="modelisation.py\\nLR / RF / GBT\\nCV par patient", fillcolor="#fdf1e6", color="#d9822b"];
  avance [label="avance.py\\nbroadcast, AQE,\\nélagage, UDF", fillcolor="#eaf4ee", color="#3f8f5a"];
  streaming [label="streaming.py\\nforeachBatch, watermark", fillcolor="#eaf4ee", color="#3f8f5a"];
  monitoring [label="monitoring.py\\nlistener, alertes", fillcolor="#eaf4ee", color="#3f8f5a"];
  optim [label="optimisation.py\\ncache, partitions", fillcolor="#eaf4ee", color="#3f8f5a"];
  { rank=same; atlas; donnees; ingestion; exploration; }
  { rank=same; features; modeles; streaming; monitoring; }
  { rank=same; avance; optim; }
  atlas -> donnees -> ingestion -> exploration;
  exploration -> features [constraint=true];
  features -> modeles -> streaming -> monitoring;
  ingestion -> avance; features -> optim;
}""", width="stretch")
    st.caption("Bleu : Fayfa (données, ingestion, exploration) · orange : Yosra (features, modèles) · "
               "vert : Anas (Spark avancé, streaming, monitoring, optimisation).")

    gauche, droite = st.columns(2)
    with gauche:
        st.subheader("Chiffres clés")
        st.markdown(f"""
- **Table de blocs** : {fr(expl['n_blocs'])} blocs, 24 Mo de Parquet, aucune lésion perdue (contrôle sur les {len(controle)} patients).
- **Intensité entre patients** : médiane de {fr(expl['mediane_intensite_min'], 1)} à {fr(expl['mediane_intensite_max'], 1)} (facteur {fr(expl['facteur_medianes'])}).
- **Effet du z-score par patient** : dispersion entre / dans les patients : {fr(expl['inter_intra_brut'], 2)} → {fr(expl['inter_intra_zscore'], 2)}.
- **Meilleur modèle** : {meta['modele']} ({', '.join(f'{k} {v}' for k, v in meta['params'].items())}), choisi sur l'AUC PR de CV ({fr(meta['auc_pr_cv'], 3)}).
- **Seuil de décision** : {fr(meta['seuil'], 3)}, réglé sur des prédictions hors pli (jamais sur le test).
""")
    with droite:
        st.subheader("Principes")
        st.markdown("""
- **Une seule SparkSession** (`local[*]`, driver 2 Go, 16 partitions de shuffle + AQE), surveillée (RAM, disque).
- **Rien de gros ne revient sur le driver** : `collect` / `toPandas` seulement sur des agrégats.
- **Pas de fuite** : découpage, plis de validation croisée et seuil faits par patient, sans le test.
- **Chaque choix est mesuré** : médiane de 3 mesures à tour de rôle, plans dans `reports/plans/`.
""")
    source("reports/exploration_resume.json", "models/meilleur_modele.json", "reports/controle_lesions_ingestion.csv",
           "reports/streaming_segmentations.csv")


# --- Page 2 : données ---------------------------------------------------------------------------------
def page_donnees() -> None:
    st.title("Données")
    expl = json_rapport(str(REPORTS / "exploration_resume.json"))
    patients = csv("exploration_patients.csv")
    centres = csv("exploration_centres.csv")

    c = st.columns(4)
    c[0].metric("Part de lésion", pct(expl["pct_lesion"], 2))
    c[1].metric("Sains pour 1 bloc de lésion", fr(expl["ratio_sain_lesion"]))
    c[2].metric("Écart d'intensité entre patients", "×" + fr(expl["facteur_medianes"]))
    c[3].metric("Dispersion entre / dans les patients", fr(expl["inter_intra_brut"], 2),
                f"{fr(expl['inter_intra_zscore'], 2)} après z-score", delta_color="off", delta_arrow="off")

    onglets = st.tabs(["Déséquilibre", "Taille des lésions", "Intensités par centre", "Figures 01 à 05"])
    with onglets[0]:
        st.write("Part de blocs de lésion pour chaque patient. La ligne pointillée est la moyenne globale.")
        d = patients.sort_values("pct_lesion").assign(rang=lambda x: range(len(x)))
        barre = alt.Chart(d).mark_bar(color=BLEU).encode(
            x=alt.X("patient_id:N", sort=None, title="Patient (trié)", axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("pct_lesion:Q", title="Blocs de lésion (%)"),
            tooltip=["patient_id", "site", alt.Tooltip("pct_lesion", format=".3f"), "n_blocs", "n_blocs_lesion"])
        ligne = alt.Chart(pd.DataFrame({"y": [expl["pct_lesion"]]})).mark_rule(color=ORANGE, strokeDash=[5, 4]).encode(y="y")
        st.altair_chart((barre + ligne).properties(height=320), width="stretch")
        st.write(f"De {fr(patients.pct_lesion.min(), 3)} % à {fr(patients.pct_lesion.max(), 2)} % selon le patient. "
                 "Conséquences : sous-échantillonnage des sains dans le train et AUC PR plutôt qu'exactitude.")
        source("reports/exploration_patients.csv")
    with onglets[1]:
        gauche, droite = st.columns([3, 2])
        with gauche:
            st.write("Volume de lésion de chaque patient (échelle logarithmique).")
            ch = alt.Chart(patients).mark_circle(size=70, color=BLEU, opacity=0.8).encode(
                x=alt.X("vol_lesion_ml:Q", scale=alt.Scale(type="log"), title="Volume de lésion (mL)"),
                y=alt.Y("site:N", title="Centre", sort="-x"),
                tooltip=["patient_id", "site", alt.Tooltip("vol_lesion_ml", format=".2f")])
            st.altair_chart(ch.properties(height=380), width="stretch")
        with droite:
            st.write("Classes de volume, utilisées pour stratifier le découpage train / test.")
            classes = pd.DataFrame(expl["classes_taille"])
            st.altair_chart(barres(classes, "n_patients", "classe", "Patients", "", decimales=0, hauteur=200),
                            width="stretch")
            st.dataframe(classes.rename(columns={"classe": "Classe", "n_patients": "Patients", "min_ml": "Min (mL)",
                                                 "max_ml": "Max (mL)"}), hide_index=True, width="stretch")
            st.write(f"Volume médian : {fr(expl['vol_lesion_ml_median'], 2)} mL.")
        source("reports/exploration_patients.csv", "reports/exploration_resume.json")
    with onglets[2]:
        st.write("Intensité brute du cerveau par centre : médiane (point) et intervalle 5 %-95 % (trait). "
                 "Échelle logarithmique : les centres n'ont pas du tout la même échelle d'intensité.")
        d = centres.sort_values("mediane")
        base = alt.Chart(d).encode(y=alt.Y("site:N", sort=list(d.site), title="Centre"))
        trait = base.mark_rule(color=GRIS, strokeWidth=2).encode(
            x=alt.X("p05:Q", scale=alt.Scale(type="log"), title="Intensité brute (log)"), x2="p95:Q")
        point = base.mark_circle(size=90, color=BLEU, opacity=1).encode(
            x="mediane:Q", tooltip=["site", "n_patients", "n_blocs", alt.Tooltip("mediane", format=".1f"),
                                    alt.Tooltip("p05", format=".1f"), alt.Tooltip("p95", format=".1f")])
        st.altair_chart((trait + point).properties(height=560), width="stretch")
        z = pd.DataFrame(expl["z_moyen_par_label"]).assign(classe=lambda x: x.label.map({0: "sain", 1: "lésion"}))
        st.write("Après le z-score par patient, la lésion est plus sombre que le tissu sain (attendu en T1) : z moyen "
                 + ", ".join(f"{r.classe} {fr(r.z_moyen, 3)}" for r in z.itertuples()) + ".")
        source("reports/exploration_centres.csv", "reports/exploration_resume.json")
    with onglets[3]:
        for nom, leg in [("01_desequilibre_classes.png", "01 : déséquilibre des classes"),
                         ("02_taille_lesions.png", "02 : taille des lésions"),
                         ("03_intensite_par_patient.png", "03 : intensité par patient, avant et après z-score"),
                         ("04_histogrammes_centres.png", "04 : histogrammes par centre"),
                         ("05_intensite_lesion_vs_sain.png", "05 : lésion contre tissu sain (z-score)")]:
            figure_png(nom, leg)


# --- Page 3 : modèles ---------------------------------------------------------------------------------
def page_modeles() -> None:
    st.title("Modèles Spark ML")
    res = csv("resultats_modeles.csv")
    meta = json_rapport(str(MODELS / "meilleur_modele.json"))
    st.write(f"Pipeline : Ecreteur → VectorAssembler → StandardScaler → classifieur. Validation croisée à 3 plis "
             f"**par patient**, choix du modèle sur l'AUC PR de CV. Modèle retenu : **{meta['modele']}**, "
             f"seuil {fr(meta['seuil'], 3)} (Dice maximal sur des prédictions hors pli).")

    st.header("Résultats sur les 13 patients de test (seuil hors pli)")
    hp = res[res.seuil_nom == "hors_pli"].copy()
    tableau = hp[["modele", "seuil", "dice", "dice_moyen_patient", "precision", "rappel", "auc_roc", "auc_pr",
                  "auc_pr_cv", "dice_hors_pli", "duree_cv_s"]].rename(columns={
        "modele": "Modèle", "seuil": "Seuil", "dice": "Dice global", "dice_moyen_patient": "Dice moyen / patient",
        "precision": "Précision", "rappel": "Rappel", "auc_roc": "AUC ROC", "auc_pr": "AUC PR",
        "auc_pr_cv": "AUC PR (CV)", "dice_hors_pli": "Dice hors pli", "duree_cv_s": "Durée CV (s)"})
    formats = {c: (lambda v: fr(v, 3)) for c in tableau.columns if c != "Modèle"}
    formats["Durée CV (s)"] = lambda v: fr(v, 0)
    st.dataframe(tableau.style.format(formats).highlight_max(
        subset=["AUC PR (CV)"], color="#fdf1e6"), hide_index=True, width="stretch")
    st.caption("Le modèle est choisi sur l'AUC PR de validation croisée (surlignée), pas sur le test. "
               "L'AUC PR du test est plus basse car le test a 1,55 % de lésion contre 25 % dans les plis rééquilibrés.")

    gauche, droite = st.columns(2)
    with gauche:
        st.subheader("Comparaison des seuils (Dice global)")
        d = res.assign(seuil_txt=res.seuil_nom.map(NOMS_SEUILS))
        ch = alt.Chart(d).mark_bar().encode(
            x=alt.X("seuil_txt:N", title=None, sort=list(NOMS_SEUILS.values()), axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("modele:N", sort=["LogisticRegression", "RandomForest", "GBT"]),
            y=alt.Y("dice:Q", title="Dice global sur le test"),
            color=alt.Color("modele:N", title="Modèle", scale=COULEURS_MODELES),
            tooltip=["modele", "seuil_txt", alt.Tooltip("seuil", format=".3f"), alt.Tooltip("dice", format=".4f")])
        st.altair_chart(ch.properties(height=300), width="stretch")
        st.caption("Seuils : 0,5 (naïf) ; corrigé 1/(1+f) du sous-échantillonnage ; hors pli (retenu, réglé sur le train). "
                   "Le seuil corrigé suppose des probabilités calibrées : faux pour la forêt (moyenne de votes).")
    with droite:
        st.subheader("Importance des features")
        imp = csv("importance_features.csv").rename(columns={"Unnamed: 0": "feature"})
        modele = st.selectbox("Modèle", [c for c in imp.columns if c != "feature"],
                              index=[c for c in imp.columns if c != "feature"].index(meta["modele"]))
        st.altair_chart(barres(imp, modele, "feature", "Importance relative", "", tri="-x", hauteur=380,
                               decimales=3), width="stretch")

    st.header("Dice par patient de test")
    dice = csv("dice_par_patient.csv")
    dice = dice[dice.seuil_nom == "hors_pli"].merge(csv("exploration_patients.csv")[["patient_id", "vol_lesion_ml"]],
                                                    on="patient_id")
    ordre = dice.sort_values("vol_lesion_ml").patient_id.drop_duplicates().tolist()
    dice["patient"] = dice.patient_id + " (" + dice.vol_lesion_ml.map(lambda v: fr(v, 1)) + " mL)"
    etiquettes = dice.drop_duplicates("patient_id").set_index("patient_id").patient
    ch = alt.Chart(dice).mark_circle(size=110, opacity=0.9).encode(
        y=alt.Y("patient:N", sort=[etiquettes[p] for p in ordre], title="Patient (volume de lésion croissant)",
                axis=alt.Axis(labelLimit=320)),
        x=alt.X("dice:Q", title="Dice (seuil hors pli)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("modele:N", title="Modèle", scale=COULEURS_MODELES),
        tooltip=["modele", "patient_id", alt.Tooltip("vol_lesion_ml", format=".2f"), alt.Tooltip("dice", format=".4f")])
    st.altair_chart(ch.properties(height=420), width="stretch")
    st.write("Le modèle marche sur les grosses lésions et échoue sur les petites : des features locales, bloc "
             "par bloc, ne voient pas la forme de la lésion.")

    with st.expander("Découpage et sous-échantillonnage"):
        st.dataframe(csv("bilan_split.csv").rename(columns={"jeu": "Jeu", "patients": "Patients", "blocs": "Blocs",
                     "blocs_lesion": "Blocs de lésion", "pct_lesion": "% lésion"}), hide_index=True,
                     width="stretch")
        st.caption("Tous les blocs de lésion sont gardés ; le test n'est pas modifié.")
    source("reports/resultats_modeles.csv", "reports/dice_par_patient.csv", "reports/importance_features.csv",
           "models/meilleur_modele.json")


# --- Page 4 : Spark avancé et optimisation ------------------------------------------------------------
def avant_apres(titre: str, avant: pd.Series, apres: pd.Series, explication: str, unite_taches: bool = True) -> None:
    st.subheader(titre)
    c = st.columns(2)
    for col, r, nom in [(c[0], avant, "Avant"), (c[1], apres, "Après")]:
        taches = f" · {int(r.taches)} tâches" if unite_taches and pd.notna(r.get("taches")) else ""
        col.metric(f"{nom} : {r.variante}", f"{fr(r.duree_mediane_s, 2)} s", taches.strip(" ·") or None,
                   delta_color="off", delta_arrow="off")
    st.caption(explication)


def page_spark() -> None:
    st.title("Spark avancé et optimisation")
    st.write("Chaque variante est mesurée 3 fois, à tour de rôle ; on garde la médiane. Un test vérifie que "
             "toutes les variantes d'une expérience donnent le même résultat.")
    av = csv("spark_avance.csv")
    bench = csv("benchmark.csv")

    def ligne(exp, var, df=av):
        return df[(df.experience == exp) & (df.variante == var)].iloc[0]

    onglets = st.tabs(["Techniques (40 patients)", "Optimisation (10 patients)", "Fenêtres et cache", "Plans physiques"])
    with onglets[0]:
        c1, c2 = st.columns(2)
        with c1:
            avant_apres("Jointure : sort-merge → broadcast", ligne("jointure", "sort_merge"), ligne("jointure", "broadcast"),
                        "La table des 40 patients est copiée dans chaque tâche : la grande table n'est ni échangée ni triée.")
            avant_apres("Élagage des partitions Parquet", ligne("elagage", "filtre_mixte"), ligne("elagage", "filtre_partition"),
                        "Un filtre sur la colonne de partition (`PartitionFilters`) ne lit qu'un dossier sur 40.")
        with c2:
            avant_apres("Adaptive Query Execution", ligne("aqe", "aqe_inactive"), ligne("aqe", "aqe_active"),
                        "Avec 200 partitions de shuffle, AQE fusionne les partitions minuscules après le shuffle.")
            st.subheader("UDF Python, Pandas UDF, fonction native")
            udf = av[av.experience == "udf"].assign(nom=lambda d: d.variante.map(
                {"native": "native (F.log1p)", "pandas_udf": "Pandas UDF (Arrow)", "udf_python": "UDF Python"}))
            st.altair_chart(barres(udf, "duree_mediane_s", "nom", "Durée médiane (s)", "", tri="x", hauteur=150,
                                   couleur=alt.Color("nom:N", legend=None, scale=alt.Scale(
                                       domain=["native (F.log1p)", "Pandas UDF (Arrow)", "UDF Python"],
                                       range=[VERT, ORANGE, GRIS]))),
                            width="stretch")
            st.caption("Même calcul : la fonction native reste dans la JVM ; une UDF envoie les données à Python.")
        source("reports/spark_avance.csv")
    with onglets[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Cache (3 actions sur les mêmes features)")
            cache = bench[bench.experience == "cache"]
            st.altair_chart(barres(cache, "duree_mediane_s", "variante", "Durée médiane (s)", "", tri="-x", hauteur=150,
                                   couleur=alt.condition("datum.retenu", alt.value(ORANGE), alt.value(BLEU))),
                            width="stretch")
            st.caption(f"×{fr(cache.duree_mediane_s.max() / cache.duree_mediane_s.min(), 2)} avec le cache "
                       f"({fr(cache.cache_memoire_mo.max(), 1)} Mo). Le cache n'aide que si le calcul coûteux est réutilisé.")
            st.subheader("Écriture partitionnée")
            ecr = bench[bench.experience == "écriture partitionnée"]
            st.altair_chart(barres(ecr, "duree_mediane_s", "variante", "Durée médiane (s)", "", tri="-x", hauteur=130,
                                   couleur=alt.condition("datum.retenu", alt.value(ORANGE), alt.value(BLEU))),
                            width="stretch")
            st.caption(" · ".join(f"{r.variante} : {int(r.fichiers)} fichiers, {fr(r.taille_mo, 1)} Mo"
                                  for r in ecr.itertuples()))
        with c2:
            st.subheader("Partitions de shuffle et AQE")
            part = bench[bench.experience == "partitions de shuffle"]
            st.altair_chart(barres(part, "duree_mediane_s", "variante", "Durée médiane (s)", "", hauteur=210, tri=None,
                                   couleur=alt.condition("datum.retenu", alt.value(ORANGE), alt.value(BLEU)),
                                   tooltip=["variante", "duree_mediane_s", "taches"]), width="stretch")
            st.dataframe(part[["variante", "duree_mediane_s", "taches"]].rename(columns={
                "variante": "Réglage", "duree_mediane_s": "Durée (s)", "taches": "Tâches"})
                .style.format({"Durée (s)": lambda v: fr(v, 2), "Tâches": lambda v: fr(v, 0)}),
                hide_index=True, width="stretch")
            st.caption("En orange : le réglage du projet. 200 partitions sans AQE créent des centaines de tâches presque vides.")
        source("reports/benchmark.csv")
    with onglets[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Calcul des voisins : 3 méthodes (10 patients)")
            vois = csv("comparaison_voisinage.csv")
            st.altair_chart(barres(vois, "duree_mediane_s", "methode", "Durée médiane (s)", "", tri="x", hauteur=200,
                                   tooltip=["methode", "duree_mediane_s", "exchange", "sort_merge_join"]),
                            width="stretch")
            st.dataframe(vois[["methode", "duree_mediane_s", "exchange", "sort", "window", "sort_merge_join"]].rename(
                columns={"methode": "Méthode", "duree_mediane_s": "Durée (s)", "exchange": "Exchange", "sort": "Sort",
                         "window": "Window", "sort_merge_join": "SortMergeJoin"})
                .style.format({"Durée (s)": lambda v: fr(v, 1)}), hide_index=True, width="stretch")
        with c2:
            st.subheader("Voisinage en cache avant la symétrie (40 patients)")
            cv = csv("cache_voisinage.csv")
            cv = cv.assign(variante=cv.variante.str.replace(" (MEMORY_AND_DISK)", "", regex=False))
            avant_apres("Plan exécuté des features", cv.iloc[0], cv.iloc[1],
                        "Sans cache, chaque branche de l'auto-jointure de symétrie recalcule ses 3 Window (6 en tout). "
                        "Avec le cache, elles sont calculées une seule fois, pour un résultat identique.")
            st.dataframe(cv[["variante", "duree_mediane_s", "taches", "window_hors_cache"]].rename(
                columns={"variante": "Variante", "duree_mediane_s": "Durée (s)", "taches": "Tâches",
                         "window_hors_cache": "Window hors cache"})
                .style.format({"Durée (s)": lambda v: fr(v, 1)}), hide_index=True, width="stretch")
            st.caption("Le cache est en MEMORY_AND_DISK. « Window hors cache » : opérateurs Window recalculés en dehors "
                       "du cache (les 3 du cache sont calculés une fois). Même résultat dans les deux cas : "
                       + ("oui." if cv.meme_resultat.all() else "non."))
        source("reports/comparaison_voisinage.csv", "reports/cache_voisinage.csv")
    with onglets[3]:
        plans = sorted(p.name for p in (REPORTS / "plans").glob("*.txt"))
        choix = st.selectbox("Plan physique", plans, index=plans.index("avance_jointure_broadcast.txt")
                             if "avance_jointure_broadcast.txt" in plans else 0)
        st.code((REPORTS / "plans" / choix).read_text(encoding="utf-8"), language="text")
        source(f"reports/plans/{choix}")


# --- Page 5 : streaming et monitoring -----------------------------------------------------------------
def page_streaming() -> None:
    st.title("Streaming et monitoring")
    seg = csv("streaming_segmentations.csv").sort_values("lot")
    seg["horodatage"] = pd.to_datetime(seg.horodatage)
    fen = csv("streaming_fenetres.csv")
    prog = csv("streaming_progression.csv")
    alertes = jsonl(str(LOGS / "alertes.jsonl"))
    seuil_ml = float(alertes.seuil_ml.iloc[0]) if not alertes.empty else 50.0

    st.write("Deux requêtes Structured Streaming : **segmentation** (une IRM par micro-lot, `foreachBatch`, même "
             "code que l'entraînement) puis **agrégats** (fenêtres de 10 min sur l'heure d'acquisition, watermark "
             "de 5 min, mode update). Les écritures sont idempotentes : un lot rejoué n'écrit rien en double.")
    segm = prog[(prog.requete == "segmentation") & (prog.lignes_entree > 0)]
    c = st.columns(5)
    c[0].metric("IRM segmentées", len(seg))
    c[1].metric("Dice moyen", fr(seg.dice.mean(), 2))
    c[2].metric("Alertes", len(alertes), f"seuil {fr(seuil_ml)} mL", delta_color="off", delta_arrow="off")
    c[3].metric("Durée médiane d'un lot", f"{fr(segm.duree_lot_ms.median() / 1000, 1)} s", "segmentation",
                delta_color="off", delta_arrow="off")
    c[4].metric("Lignes écartées (watermark)", int(prog.lignes_tardives_ecartees.max()))

    st.header("Les 6 IRM : volume réel et prédit")
    d = seg.melt(id_vars=["patient_id", "lot", "dice", "alerte"], value_vars=["vol_lesion_reel_ml", "vol_lesion_predit_ml"],
                 var_name="type", value_name="volume")
    d["type"] = d["type"].map({"vol_lesion_reel_ml": "réel", "vol_lesion_predit_ml": "prédit"})
    ordre = seg.patient_id.tolist()
    barre = alt.Chart(d).mark_bar().encode(
        y=alt.Y("patient_id:N", sort=ordre, title="IRM (ordre d'arrivée)"), yOffset=alt.YOffset("type:N", sort=["réel", "prédit"]),
        x=alt.X("volume:Q", title="Volume de lésion (mL)"),
        color=alt.Color("type:N", title="", scale=alt.Scale(domain=["réel", "prédit"], range=[GRIS, BLEU])),
        tooltip=["patient_id", "type", alt.Tooltip("volume", format=".1f"), alt.Tooltip("dice", format=".3f"), "alerte"])
    regle = alt.Chart(pd.DataFrame({"x": [seuil_ml]})).mark_rule(color=ORANGE, strokeDash=[5, 4]).encode(x="x")
    st.altair_chart((barre + regle).properties(height=330), width="stretch")
    st.caption(f"Pointillés : seuil d'alerte ({fr(seuil_ml)} mL). Le modèle surestime les grosses lésions, d'où une "
               "fausse alerte près du seuil.")
    tableau = seg[["lot", "patient_id", "horodatage", "vol_lesion_reel_ml", "vol_lesion_predit_ml", "dice", "alerte",
                   "duree_s"]].rename(columns={"lot": "Lot", "patient_id": "IRM", "horodatage": "Acquisition",
                   "vol_lesion_reel_ml": "Réel (mL)", "vol_lesion_predit_ml": "Prédit (mL)", "dice": "Dice",
                   "alerte": "Alerte", "duree_s": "Durée (s)"})
    st.dataframe(tableau.style.format({"Réel (mL)": "{:.1f}", "Prédit (mL)": "{:.1f}", "Dice": "{:.3f}",
                                       "Durée (s)": "{:.1f}", "Acquisition": "{:%H:%M}"}, decimal=","),
                 hide_index=True, width="stretch")

    st.header("Fenêtres de temps et watermark")
    # une IRM est écartée si la fin de sa fenêtre est déjà passée sous le watermark (plus grande heure vue - 5 min)
    deja_vu = seg.horodatage.cummax().shift(1)
    fin_fenetre = seg.horodatage.dt.floor("10min") + pd.Timedelta(minutes=10)
    seg["statut"] = np.where(fin_fenetre <= deja_vu - pd.Timedelta(minutes=5), "écartée (trop en retard)",
                             "comptée dans sa fenêtre")
    fen_d = fen.assign(debut=pd.to_datetime(fen.debut), fin=pd.to_datetime(fen.fin))
    fen_d["milieu"] = fen_d.debut + (fen_d.fin - fen_d.debut) / 2
    fen_d["etiquette"] = ("fenêtre " + fen_d.debut.dt.strftime("%H:%M") + "-" + fen_d.fin.dt.strftime("%H:%M") + " : "
                          + fen_d.n_irm.astype(str) + " IRM, " + fen_d.n_alertes.astype(str) + " alertes")
    zones = alt.Chart(fen_d).mark_rect(opacity=0.12, color=BLEU, stroke="white", strokeWidth=4).encode(
        x="debut:T", x2="fin:T")
    etiquettes = alt.Chart(fen_d).mark_text(color="#333", fontSize=11).encode(
        x="milieu:T", y=alt.value(12), text="etiquette:N")
    points = alt.Chart(seg).mark_circle(size=160).encode(
        x=alt.X("horodatage:T", title="Heure d'acquisition (temps de l'événement)", axis=alt.Axis(format="%H:%M")),
        y=alt.Y("lot:O", title="Ordre d'arrivée (lot)"),
        color=alt.Color("statut:N", title="", scale=alt.Scale(domain=["comptée dans sa fenêtre", "écartée (trop en retard)"],
                                                               range=[BLEU, ORANGE])),
        tooltip=["patient_id", alt.Tooltip("horodatage:T", format="%H:%M"), "lot", "statut"])
    st.altair_chart((zones + points + etiquettes).properties(height=300), width="stretch")
    tard = prog[prog.lignes_tardives_ecartees > 0]
    if not tard.empty:
        r = tard.iloc[0]
        st.write(f"L'IRM acquise à 08:01 arrive en dernier. Le watermark vaut alors **{str(r.watermark)[11:16]}** "
                 f"(08:16 − 5 min) : la fenêtre 08:00-08:10 est fermée, et la ligne est écartée de l'agrégation "
                 f"(lot {int(r.lot)} de la requête « agregats »). Elle est quand même segmentée par la première requête.")
    fen_aff = fen.assign(debut=pd.to_datetime(fen.debut).dt.strftime("%H:%M"), fin=pd.to_datetime(fen.fin).dt.strftime("%H:%M"))
    st.dataframe(fen_aff.rename(columns={"debut": "Début", "fin": "Fin", "n_irm": "IRM", "n_centres": "Centres",
                                     "vol_predit_moyen_ml": "Volume prédit moyen (mL)", "vol_predit_max_ml": "Max (mL)",
                                     "n_alertes": "Alertes", "dice_moyen": "Dice moyen",
                                     "jours_post_avc_moyen": "Jours depuis l'AVC", "lot": "Dernier lot"})
                 .style.format({"Volume prédit moyen (mL)": lambda v: fr(v, 1), "Max (mL)": lambda v: fr(v, 1),
                                "Dice moyen": lambda v: fr(v, 3), "Jours depuis l'AVC": lambda v: fr(v, 0)}),
                 hide_index=True, width="stretch")

    st.header("Durée des lots (StreamingQueryListener)")
    p = prog.copy()
    p["duree_s"] = p.duree_lot_ms / 1000
    p["contenu"] = np.where(p.lignes_entree > 0, "lot avec donnée", "lot vide (fait avancer le watermark)")
    ch = alt.Chart(p).mark_bar().encode(
        x=alt.X("lot:O", title="Numéro de lot"), y=alt.Y("duree_s:Q", title="Durée du lot (s)"),
        color=alt.Color("contenu:N", title="", scale=alt.Scale(range=[BLEU, "#c9d3dd"]),
                        legend=alt.Legend(labelLimit=400)),
        column=alt.Column("requete:N", title=None, sort=["segmentation", "agregats"],
                          header=alt.Header(labelFontSize=13, labelFontWeight="bold")),
        tooltip=["requete", "lot", alt.Tooltip("duree_s", format=".1f"), "lignes_entree", "watermark", "lignes_etat",
                 "lignes_tardives_ecartees"])
    st.altair_chart(ch.properties(width=380, height=240).resolve_scale(x="independent")
                    .configure_legend(orient="bottom"))
    with st.expander("Évolution du watermark et de l'état (requête « agregats »)"):
        st.dataframe(prog[prog.requete == "agregats"][["lot", "lignes_entree", "watermark", "lignes_etat",
                                                        "lignes_tardives_ecartees", "duree_lot_ms"]],
                     hide_index=True, width="stretch")
    st.subheader("Alertes")
    if alertes.empty:
        st.info("Aucune alerte enregistrée.")
    else:
        alertes = alertes.assign(
            date_alerte=pd.to_datetime(alertes.date_alerte).dt.strftime("%d/%m/%Y %H:%M:%S"),
            horodatage_irm=pd.to_datetime(alertes.horodatage_irm).dt.strftime("%d/%m/%Y %H:%M"))
        st.dataframe(alertes.rename(columns={"date_alerte": "Date de l'alerte (UTC)", "patient_id": "IRM", "site": "Centre",
                                             "horodatage_irm": "Acquisition", "vol_lesion_predit_ml": "Volume prédit (mL)",
                                             "seuil_ml": "Seuil (mL)"})
                     .style.format({"Volume prédit (mL)": lambda v: fr(v, 1), "Seuil (mL)": lambda v: fr(v, 0)}),
                     hide_index=True, width="stretch")
    source("reports/streaming_segmentations.csv", "reports/streaming_fenetres.csv", "reports/streaming_progression.csv",
           "logs/alertes.jsonl")


# --- Page 6 : segmentation d'un patient de test -------------------------------------------------------
@st.cache_resource
def modele_local() -> ModeleLocal:
    return ModeleLocal(MODELS / "meilleur_modele")


@st.cache_data(max_entries=4, show_spinner=False)
def predictions(patient_id: str, seuil: float) -> pd.DataFrame:
    f = lire_features(config.FEATURES_DIR / "test", patient_id)
    f["p_lesion"] = modele_local().probabilite(f)
    f["prediction"] = (f.p_lesion >= seuil).astype(int)
    return f[["x", "y", "z", "label", "p_lesion", "prediction"]]


@st.cache_data(max_entries=16, show_spinner=False)
def coupe_cache(patient_id: str, t1_rel: str, masque_rel: str, taille: tuple, indice: int, seuil: float) -> dict:
    pred = predictions(patient_id, seuil)
    return coupe(config.ATLAS_DIR, t1_rel, masque_rel, pred[pred.prediction == 1], taille, indice)


def page_segmentation() -> None:
    st.title("Segmentation d'un patient de test")
    st.write("Le modèle sauvegardé est appliqué **sans Spark** : ses étapes (écrêtage, standardisation, 100 arbres) "
             "sont relues dans `models/meilleur_modele` et recalculées avec numpy, sur les features déjà calculées "
             "par l'étape 5. Vérifié : même Dice que Spark pour les 13 patients de test.")
    meta = json_rapport(str(MODELS / "meilleur_modele.json"))
    seuil = float(meta["seuil"])
    split = pd.read_csv(config.DATA_DIR / "split_patients.csv")
    test = split[split.split == "test"].merge(csv("exploration_patients.csv")[["patient_id", "site", "vol_lesion_ml"]],
                                              on="patient_id").sort_values("vol_lesion_ml")
    manifeste = pd.read_csv(config.MANIFESTE_PATH).set_index("patient_id")
    controle = csv("controle_lesions_ingestion.csv").set_index("patient_id")

    libelles = {r.patient_id: f"{r.patient_id} · {r.site} · lésion {fr(r.vol_lesion_ml, 2)} mL (classe {r.classe})"
                for r in test.itertuples()}
    patient = st.selectbox("Patient de test (13 patients, du plus petit au plus gros volume de lésion)",
                           list(libelles), index=len(libelles) - 3, format_func=libelles.get)
    with st.spinner("Prédiction des blocs du patient avec le modèle (environ 10 s la première fois)…"):
        pred = predictions(patient, seuil)
    vol_bloc = float(controle.loc[patient, "vol_bloc_mm3"])
    reel, predit = int(pred.label.sum()), int(pred.prediction.sum())
    vp = int((pred.label & pred.prediction).sum())
    dice = 2 * vp / (reel + predit) if reel + predit else 1.0
    c = st.columns(5)
    c[0].metric("Blocs du patient", fr(len(pred)))
    c[1].metric("Lésion réelle", f"{fr(reel * vol_bloc / 1000, 1)} mL", f"{fr(reel)} blocs", delta_color="off", delta_arrow="off")
    c[2].metric("Lésion prédite", f"{fr(predit * vol_bloc / 1000, 1)} mL", f"{fr(predit)} blocs", delta_color="off", delta_arrow="off")
    c[3].metric("Blocs bien trouvés", fr(vp))
    c[4].metric("Dice (blocs)", fr(dice, 3))

    taille = tuple(int(controle.loc[patient, k]) for k in ("bloc_x", "bloc_y", "bloc_z"))
    t1_rel, masque_rel = manifeste.loc[patient, "t1_rel"], manifeste.loc[patient, "masque_rel"]
    import nibabel as nib
    entete = nib.load(str(config.ATLAS_DIR / t1_rel))
    axe, sens = axe_haut_bas(entete.affine)
    n = entete.shape[axe]
    les = pred[pred.label == 1]
    ref = les if not les.empty else pred[pred.prediction == 1]
    if ref.empty:
        defaut = n // 2
    else:   # couche de blocs qui contient le plus de lésion réelle (ou prédite à défaut)
        couche = int(ref["xyz"[axe]].value_counts().idxmax())
        i = min(couche * taille[axe] + taille[axe] // 2, n - 1)
        defaut = i if sens > 0 else n - 1 - i
    gauche, droite = st.columns([1, 3])
    with gauche:
        indice = st.slider("Coupe axiale (de bas en haut)", 0, n - 1, defaut)
        voir_reel = st.checkbox("Lésion réelle (masque, contour)", value=True)
        voir_predit = st.checkbox("Lésion prédite (blocs)", value=True)
        st.caption(f"Coupe par défaut : celle qui contient le plus de lésion réelle. Blocs de {taille[0]}×{taille[1]}"
                   f"×{taille[2]} voxels ; seuil {fr(seuil, 3)}.")
    with st.spinner("Lecture de la coupe…"):
        r = coupe_cache(patient, t1_rel, masque_rel, taille, indice, seuil)
    with droite:
        zoom = r["zoom"]
        autres = [k for k in range(3) if k != axe]
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(r["image"].T, cmap="gray", origin="lower", aspect=zoom[autres[1]] / zoom[autres[0]])
        legende = []
        if voir_predit and r["predit"].any():
            calque = np.ma.masked_where(~r["predit"].T, r["predit"].T)
            ax.imshow(calque, cmap=matplotlib.colors.ListedColormap([BLEU]), alpha=0.45, origin="lower",
                      aspect=zoom[autres[1]] / zoom[autres[0]], interpolation="nearest")
            legende.append(Patch(facecolor=BLEU, alpha=0.45, label="lésion prédite (blocs)"))
        if voir_reel and r["reel"].any():
            ax.contour(r["reel"].T.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.6)
            legende.append(Patch(facecolor="none", edgecolor=ORANGE, linewidth=1.6, label="lésion réelle (masque)"))
        if legende:
            ax.legend(handles=legende, loc="upper right", fontsize=9, framealpha=0.85)
        ax.set_title(f"{patient}, coupe {indice + 1}/{n} · réel {fr(int(r['reel'].sum()))} voxels dans cette coupe",
                     fontsize=10, loc="left")
        ax.set_xlabel("← gauche du patient · droite du patient → (avant en haut)",
                      fontsize=8, color="#555")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    st.caption("Sources : features de `data/features/test`, IRM et masque ATLAS (une coupe lue avec nibabel), "
               "modèle `models/meilleur_modele`, taille des blocs dans `reports/controle_lesions_ingestion.csv`.")


# --- Menu ---------------------------------------------------------------------------------------------
PAGES = {
    "Vue d'ensemble": page_vue_ensemble,
    "Données": page_donnees,
    "Modèles": page_modeles,
    "Spark avancé et optimisation": page_spark,
    "Streaming et monitoring": page_streaming,
    "Segmentation": page_segmentation,
}

with st.sidebar:
    st.markdown("### 🧠 AVC · Spark")
    st.caption("Segmentation des lésions d'AVC, ATLAS v3")
    # ?page=3 dans l'adresse ouvre directement la 3e page (lien à partager pendant la démonstration)
    demande = st.query_params.get("page", "1")
    depart = int(demande) - 1 if demande.isdigit() and 1 <= int(demande) <= len(PAGES) else 0
    choix = st.radio("Pages", list(PAGES), index=depart, label_visibility="collapsed")
    st.divider()
    st.caption("Relit les sorties des scripts : aucun calcul Spark n'est relancé.")

PAGES[choix]()
