"""Étape 9 : monitoring du streaming.

- JournalProgression : StreamingQueryListener qui écrit chaque lastProgress (JSON) dans
  logs/streaming_progression.jsonl et résume chaque lot dans le journal ;
- alerter : alerte quand une lésion prédite dépasse SEUIL_ALERTE_ML (journal + logs/alertes.jsonl) ;
- rapport_monitoring : tableau et figure des lots à partir du fichier de progression.

La surveillance des ressources de la machine (disque, RAM) est dans config.Surveillance.

Usage (rapport seul, après un passage du streaming) : python -m src.monitoring
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql.streaming import StreamingQueryListener

from src import config
from src.exploration import BLEU, ORANGE, TEXTE, TEXTE_2, style_axes
from src.outils import vers_markdown

log = config.get_logger("monitoring")


class JournalProgression(StreamingQueryListener):
    """Écrit la progression de chaque lot de chaque requête de streaming."""

    def __init__(self, chemin: Path = config.PROGRESSION_PATH):
        super().__init__()
        self.chemin = chemin
        self.chemin.parent.mkdir(parents=True, exist_ok=True)

    def onQueryStarted(self, event) -> None:
        log.info("Requête de streaming « %s » démarrée (id %s)", event.name, event.id)

    def onQueryProgress(self, event) -> None:
        p = event.progress
        with self.chemin.open("a", encoding="utf-8") as f:
            f.write(json.dumps(json.loads(p.json), ensure_ascii=False) + "\n")
        duree = p.durationMs.get("triggerExecution", 0) if p.durationMs else 0
        if p.numInputRows:
            log.info("[%s] lot %d : %d ligne(s) en entrée, %.2f lignes/s traitées, %d ms",
                     p.name, p.batchId, p.numInputRows, p.processedRowsPerSecond or 0.0, duree)

    def onQueryIdle(self, event) -> None:
        pass

    def onQueryTerminated(self, event) -> None:
        if event.exception:
            log.error("Requête %s arrêtée sur une erreur : %s", event.id, event.exception)
        else:
            log.info("Requête %s arrêtée", event.id)


def deja_alerte(patient_id: str, horodatage, chemin: Path = config.ALERTES_PATH) -> bool:
    """Vrai si une alerte existe déjà pour cette IRM (même patient, même heure d'acquisition)."""
    if not chemin.exists():
        return False
    for texte in chemin.read_text(encoding="utf-8").splitlines():
        if texte.strip():
            a = json.loads(texte)
            if a["patient_id"] == patient_id and a["horodatage_irm"] == str(horodatage):
                return True
    return False


def alerter(patient_id: str, vol_ml: float, horodatage, site: str | None = None,
            seuil_ml: float = config.SEUIL_ALERTE_ML, chemin: Path = config.ALERTES_PATH) -> bool:
    """Enregistre une alerte si le volume de lésion prédit dépasse le seuil. Renvoie True si alerte."""
    if vol_ml is None or vol_ml < seuil_ml:
        return False
    if deja_alerte(patient_id, horodatage, chemin):
        # lot rejoué après une reprise : l'alerte de cette IRM est déjà enregistrée
        log.info("Alerte déjà enregistrée pour %s (%s) : pas de doublon", patient_id, horodatage)
        return True
    alerte = {"date_alerte": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "patient_id": patient_id, "site": site, "horodatage_irm": str(horodatage),
              "vol_lesion_predit_ml": round(float(vol_ml), 2), "seuil_ml": seuil_ml}
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(alerte, ensure_ascii=False) + "\n")
    log.warning("ALERTE grosse lésion : %s, %.1f mL prédits (seuil %.0f mL)", patient_id, vol_ml, seuil_ml)
    return True


def lire_progression(chemin: Path = config.PROGRESSION_PATH) -> pd.DataFrame:
    """Une ligne par lot et par requête, avec les mesures utiles."""
    if not chemin.exists():
        return pd.DataFrame()
    lignes = []
    for texte in chemin.read_text(encoding="utf-8").splitlines():
        if not texte.strip():
            continue
        p = json.loads(texte)
        duree = p.get("durationMs", {})
        lignes.append({"requete": p.get("name"), "lot": p.get("batchId"), "horodatage": p.get("timestamp"),
                       "lignes_entree": p.get("numInputRows", 0),
                       "lignes_par_s_traitees": p.get("processedRowsPerSecond", 0.0),
                       "duree_lot_ms": duree.get("triggerExecution", 0),
                       "duree_addBatch_ms": duree.get("addBatch", 0),
                       "watermark": (p.get("eventTime") or {}).get("watermark"),
                       "lignes_etat": sum(o.get("numRowsTotal", 0) for o in p.get("stateOperators", [])),
                       "lignes_tardives_ecartees": sum(o.get("numRowsDroppedByWatermark", 0)
                                                       for o in p.get("stateOperators", []))})
    return pd.DataFrame(lignes)


def fig_progression(prog: pd.DataFrame, chemin: Path) -> None:
    """Durée de chaque lot non vide, pour chaque requête."""
    d = prog[prog.lignes_entree > 0]
    requetes = list(dict.fromkeys(d.requete))
    fig, axes = plt.subplots(1, max(len(requetes), 1), figsize=(11, 4), squeeze=False)
    for ax, (req, couleur) in zip(axes[0], zip(requetes, [BLEU, ORANGE])):
        r = d[d.requete == req]
        ax.bar(r.lot.astype(str), r.duree_lot_ms / 1000, color=couleur, width=0.6)
        for x, (s, tard, wm) in enumerate(zip(r.duree_lot_ms / 1000, r.lignes_tardives_ecartees, r.watermark)):
            if tard:
                ax.annotate(f"{tard} ligne en retard écartée\n(watermark {str(wm)[11:16]})", (x, s),
                            xytext=(x, r.duree_lot_ms.max() / 1000 * 1.12), textcoords="data", ha="right", va="center",
                            fontsize=8, color=TEXTE,
                            arrowprops={"arrowstyle": "-", "color": TEXTE_2, "lw": 0.8})
        ax.set_xlabel("Numéro de lot", color=TEXTE)
        ax.set_ylabel("Durée du lot (s)", color=TEXTE)
        ax.set_title(f"Requête « {req} »", color=TEXTE, loc="left")
        style_axes(ax)
        ax.set_ylim(0, r.duree_lot_ms.max() / 1000 * 1.25)
    fig.suptitle("Streaming : durée des lots non vides, une IRM par lot (StreamingQueryListener)", color=TEXTE,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def rapport_monitoring() -> pd.DataFrame:
    prog = lire_progression()
    if prog.empty:
        log.warning("Aucune progression enregistrée dans %s", config.PROGRESSION_PATH)
        return prog
    prog.to_csv(config.REPORTS_DIR / "streaming_progression.csv", index=False)
    fig_progression(prog, config.FIGURES_DIR / "08_streaming_lots.png")
    resume = (prog.groupby("requete")
              .agg(lots=("lot", "nunique"), lots_non_vides=("lignes_entree", lambda s: int((s > 0).sum())),
                   lignes=("lignes_entree", "sum"),
                   duree_mediane_lot_s=("duree_lot_ms", lambda s: round(float(s[s > 0].median()) / 1000, 2)),
                   lignes_tardives_ecartees=("lignes_tardives_ecartees", "max"))
              .reset_index())
    alertes = (pd.read_json(config.ALERTES_PATH, lines=True) if config.ALERTES_PATH.exists()
               and config.ALERTES_PATH.stat().st_size else pd.DataFrame())
    texte = ["# Monitoring du streaming\n",
             f"Progression de chaque lot : `{config.PROGRESSION_PATH.name}` "
             "(une ligne JSON par lot, écrite par le StreamingQueryListener).\n",
             "\n## Résumé par requête\n\n", vers_markdown(resume), "\n",
             f"\n## Alertes (lésion prédite >= {config.SEUIL_ALERTE_ML:g} mL)\n\n",
             vers_markdown(alertes) if not alertes.empty else "Aucune alerte.", "\n"]
    (config.REPORTS_DIR / "monitoring.md").write_text("".join(texte), encoding="utf-8")
    log.info("Rapport de monitoring : %d lots, %d alerte(s)", len(prog), len(alertes))
    return resume


if __name__ == "__main__":
    rapport_monitoring()
