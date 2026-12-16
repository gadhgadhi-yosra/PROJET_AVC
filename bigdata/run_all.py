"""Exécute tout le projet, étape par étape, puis les tests.

Chaque étape tourne dans son propre processus Python (une session Spark à la fois).
On s'arrête à la première étape en échec.

Exemples :
    python run_all.py                      # tout, sur les 40 patients (environ 2 h, surtout l'étape 6)
    python run_all.py --rapide             # chaîne complète sur 3 patients, grille réduite (vérification)
    python run_all.py --depuis features    # reprend à partir d'une étape
    python run_all.py --seulement streaming
    python run_all.py --sans-tests
    python run_all.py --relances 30        # relance une étape arrêtée par la surveillance (RAM ou disque)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJET = Path(__file__).resolve().parent

# (nom, module, accepte --limite)
ETAPES = [
    ("donnees", "src.donnees", False),
    ("ingestion", "src.ingestion", True),
    ("exploration", "src.exploration", False),
    ("features", "src.features", True),
    ("modelisation", "src.modelisation", False),
    ("avance", "src.avance", True),
    ("streaming", "src.streaming", False),
    ("optimisation", "src.optimisation", True),
]


def executer(commande: list[str], env: dict) -> tuple[int, float]:
    debut = time.perf_counter()
    code = subprocess.call(commande, cwd=PROJET, env=env)
    return code, time.perf_counter() - debut


def attendre_ram(minimum_go: float, pause_s: int = 30) -> None:
    """Attend que la RAM disponible repasse au-dessus du minimum (après un arrêt par la surveillance)."""
    import psutil
    while (dispo := psutil.virtual_memory().available / 1024 ** 3) < minimum_go:
        print(f"  RAM disponible {dispo:.2f} Go < {minimum_go} Go, nouvelle vérification dans {pause_s} s", flush=True)
        time.sleep(pause_s)


def executer_avec_relances(commande: list[str], env: dict, relances: int, ram_go: float) -> tuple[int, float]:
    """Relance l'étape si la surveillance l'a arrêtée (code 2) ; les étapes longues reprennent leur point de reprise."""
    total = 0.0
    for essai in range(relances + 1):
        if essai:
            print(f"  Arrêt par la surveillance, relance {essai}/{relances}", flush=True)
            time.sleep(60)
            attendre_ram(ram_go)
        code, duree = executer(commande, env)
        total += duree
        if code != 2:
            break
    return code, total


def main() -> int:
    noms = [e[0] for e in ETAPES]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--depuis", choices=noms, help="première étape à exécuter")
    parser.add_argument("--seulement", choices=noms, help="n'exécuter que cette étape")
    parser.add_argument("--rapide", action="store_true",
                        help="3 patients et grille réduite : vérifie la chaîne en quelques minutes")
    parser.add_argument("--sans-tests", action="store_true", help="ne pas lancer pytest à la fin")
    parser.add_argument("--relances", type=int, default=0,
                        help="nombre de relances d'une étape arrêtée par la surveillance (code 2)")
    parser.add_argument("--ram-relance", type=float, default=2.5,
                        help="RAM disponible (Go) attendue avant chaque relance")
    args = parser.parse_args()

    env = dict(os.environ)
    if args.rapide:
        env["AVC_GRILLE_MODELES"] = "reduite"
        env["AVC_N_IRM_STREAMING"] = env.get("AVC_N_IRM_STREAMING", "3")
    etapes = ETAPES
    if args.seulement:
        etapes = [e for e in ETAPES if e[0] == args.seulement]
    elif args.depuis:
        etapes = ETAPES[noms.index(args.depuis):]

    bilan = []
    for nom, module, limite in etapes:
        commande = [sys.executable, "-m", module]
        if args.rapide and limite:
            commande += ["--limite", "3"]
        print(f"\n=== Étape {nom} : {' '.join(commande[1:])}", flush=True)
        code, duree = executer_avec_relances(commande, env, args.relances, args.ram_relance)
        bilan.append((nom, code, duree))
        if code != 0:
            raison = ("arrêt par la surveillance des ressources (disque ou RAM sous les seuils)"
                      if code == 2 else f"code de sortie {code}")
            print(f"\nÉchec de l'étape {nom} : {raison}. Voir logs/projet.log.", flush=True)
            break
    else:
        if not args.sans_tests:
            print("\n=== Tests (pytest)", flush=True)
            code, duree = executer_avec_relances([sys.executable, "-m", "pytest"], env, args.relances,
                                                 args.ram_relance)
            bilan.append(("tests", code, duree))

    print("\nRésumé :")
    for nom, code, duree in bilan:
        print(f"  {nom:<13} {'ok' if code == 0 else 'ÉCHEC (' + str(code) + ')':<11} {duree / 60:6.1f} min")
    return 0 if all(code == 0 for _, code, _ in bilan) else 1


if __name__ == "__main__":
    sys.exit(main())
