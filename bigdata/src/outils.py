"""Petites fonctions communes aux rapports."""
from __future__ import annotations

import numpy as np
import pandas as pd


def vers_markdown(df: pd.DataFrame, decimales: int = 3) -> str:
    """Tableau markdown simple (sans dépendance supplémentaire)."""
    def cellule(v):
        if v is None:
            return ""
        if isinstance(v, (bool, np.bool_)):
            return "oui" if v else "non"
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "" if np.isnan(v) else str(v)
            return f"{int(v)}" if float(v).is_integer() else f"{v:.{decimales}f}".rstrip("0").rstrip(".")
        return str(v).replace("|", "\\|")
    entete = "| " + " | ".join(map(str, df.columns)) + " |"
    separation = "|" + "|".join("---" for _ in df.columns) + "|"
    lignes = ["| " + " | ".join(cellule(v) for v in ligne) + " |" for ligne in df.itertuples(index=False)]
    return "\n".join([entete, separation, *lignes])
