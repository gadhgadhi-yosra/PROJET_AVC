"""Paramètres centralisés du projet et création de l'unique SparkSession.

Tous les chemins sont construits avec pathlib à partir de l'emplacement de ce fichier.
Chaque valeur peut être surchargée par une variable d'environnement (voir le README).
"""
from __future__ import annotations

import atexit
import logging
import os
import shutil
import sys
import threading
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
# bigdata/src/config.py -> bigdata/ est la racine du livrable
PROJET_DIR = Path(__file__).resolve().parents[1]
DEPOT_DIR = PROJET_DIR.parent


def _chemin_env(nom: str, defaut: Path) -> Path:
    """Chemin lu dans une variable d'environnement, sinon valeur par défaut."""
    valeur = os.environ.get(nom)
    return Path(valeur).expanduser().resolve() if valeur else defaut


# Données ATLAS v3 déjà extraites : on les lit sur place, sans copie
ATLAS_DIR = _chemin_env("AVC_ATLAS_DIR", DEPOT_DIR / "data" / "ATLAS3_Training_Raw")

DATA_DIR = PROJET_DIR / "data"
MANIFESTE_PATH = DATA_DIR / "manifeste_patients.csv"
VOXELS_DIR = DATA_DIR / "voxels"            # table de voxels en Parquet
PATIENTS_DIR = DATA_DIR / "patients"        # infos patients (table statique)
FEATURES_DIR = DATA_DIR / "features"
INCOMING_DIR = DATA_DIR / "incoming"        # dossier surveillé par le streaming
STREAMING_DIR = DATA_DIR / "streaming"
CHECKPOINT_DIR = STREAMING_DIR / "checkpoints"
MODELS_DIR = PROJET_DIR / "models"
REPORTS_DIR = PROJET_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = PROJET_DIR / "logs"
SPARK_TMP_DIR = DATA_DIR / "spark_tmp"

# winutils.exe et hadoop.dll (Windows uniquement)
HADOOP_HOME = _chemin_env("HADOOP_HOME", DEPOT_DIR / ".tools" / "hadoop")

# --- Paramètres des expériences ----------------------------------------------
SEED = int(os.environ.get("AVC_SEED", 42))
N_PATIENTS = int(os.environ.get("AVC_N_PATIENTS", 40))

# Agrégation par blocs (étape 3) : grille commune d'environ 2 mm
TAILLE_BLOC_MM = float(os.environ.get("AVC_TAILLE_BLOC_MM", 2.0))
SEUIL_LESION = float(os.environ.get("AVC_SEUIL_LESION", 0.5))   # label = 1 si frac_lesion >= seuil
SEUIL_CERVEAU = float(os.environ.get("AVC_SEUIL_CERVEAU", 0.5))  # bloc gardé si frac_cerveau >= seuil
# nombre de lectures NIfTI simultanées : chaque worker Python peut monter à quelques centaines de Mo
PARALLELISME_NIFTI = int(os.environ.get("AVC_PARALLELISME_NIFTI", 2))

# Garde-fous vérifiés au démarrage de Spark : en dessous, le script s'arrête
MIN_DISQUE_GO = float(os.environ.get("AVC_MIN_DISQUE_GO", 8))   # espace libre sur le disque du projet
MIN_RAM_GO = float(os.environ.get("AVC_MIN_RAM_GO", 1))         # RAM disponible
SURVEILLANCE_PERIODE_S = float(os.environ.get("AVC_SURVEILLANCE_PERIODE_S", 5))  # contrôle pendant l'exécution

# Features et découpage (étape 5)
PART_TEST = float(os.environ.get("AVC_PART_TEST", 0.3))            # part des patients en test
N_FOLDS = int(os.environ.get("AVC_N_FOLDS", 3))                    # plis de validation croisée (par patient)
RATIO_SAIN_LESION = float(os.environ.get("AVC_RATIO_SAIN_LESION", 3.0))  # blocs sains gardés par bloc de lésion (train)
# calcul des voisins : "fenetres" ou "explode" (choix justifié par features --comparer-voisinage)
VOISINAGE_METHODE = os.environ.get("AVC_VOISINAGE_METHODE", "fenetres")

# Modélisation (étape 6) : "complete" ou "reduite" (une valeur par hyperparamètre, pour les essais)
GRILLE_MODELES = os.environ.get("AVC_GRILLE_MODELES", "complete")

# Streaming et monitoring (étapes 8 et 9)
INFOS_PATIENTS_DIR = DATA_DIR / "infos_patients"           # table statique : tous les sujets ATLAS
RESULTATS_STREAMING_DIR = STREAMING_DIR / "segmentations"  # une ligne par IRM segmentée
AGREGATS_STREAMING_DIR = STREAMING_DIR / "agregats"        # agrégats par fenêtre de temps
N_IRM_STREAMING = int(os.environ.get("AVC_N_IRM_STREAMING", 6))       # IRM envoyées par le simulateur
INTERVALLE_ARRIVEE_S = float(os.environ.get("AVC_INTERVALLE_ARRIVEE_S", 8))   # délai réel entre deux arrivées
ECART_EVENEMENTS_MIN = 4             # écart simulé entre deux acquisitions (temps de l'événement)
FENETRE_STREAMING = "10 minutes"     # fenêtre d'agrégation sur le temps de l'acquisition
WATERMARK_STREAMING = "5 minutes"    # retard toléré
DECLENCHEMENT_STREAMING = "5 seconds"
SEUIL_ALERTE_ML = float(os.environ.get("AVC_SEUIL_ALERTE_ML", 50))    # lésion prédite jugée volumineuse
PROGRESSION_PATH = LOGS_DIR / "streaming_progression.jsonl"
ALERTES_PATH = LOGS_DIR / "alertes.jsonl"

# Motifs des fichiers ATLAS (structure BIDS : <centre>/sub-*/ses-*/anat/)
MOTIF_T1 = "*/sub-*/ses-*/anat/*_desc-brain_T1w.nii.gz"
SUFFIXE_T1 = "_space-orig_desc-brain_T1w.nii.gz"
SUFFIXE_MASQUE = "_space-orig_label-lesion_desc-T1lesion_mask.nii.gz"
SUFFIXE_META = "_metadata.csv"

# --- Paramètres Spark --------------------------------------------------------
SPARK_MASTER = os.environ.get("AVC_SPARK_MASTER", "local[*]")
SPARK_APP_NAME = "segmentation-avc"
# en mode local, les tâches tournent dans la JVM du driver : c'est elle qui porte toute la mémoire.
# 6g puis 4g faisaient tomber la RAM libre près de zéro sur une machine de 16 Go dont 3 Go libres
# au repos, et Windows agrandissait alors son fichier d'échange jusqu'à remplir le disque (étape 5)
SPARK_DRIVER_MEMORY = os.environ.get("AVC_DRIVER_MEMORY", "2g")
SPARK_SHUFFLE_PARTITIONS = int(os.environ.get("AVC_SHUFFLE_PARTITIONS", 16))
SPARK_CONF = {
    "spark.driver.memory": SPARK_DRIVER_MEMORY,
    "spark.sql.shuffle.partitions": str(SPARK_SHUFFLE_PARTITIONS),
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.adaptive.coalescePartitions.enabled": "true",
    "spark.sql.execution.arrow.pyspark.enabled": "true",
    "spark.sql.execution.arrow.maxRecordsPerBatch": "20000",
    "spark.sql.session.timeZone": "UTC",
    "spark.sql.warehouse.dir": (DATA_DIR / "spark-warehouse").as_uri(),
    "spark.ui.showConsoleProgress": "false",
    # trace Python complète si un worker plante
    "spark.python.worker.faulthandler.enabled": "true",
    "spark.sql.execution.pyspark.udf.faulthandler.enabled": "true",
}


# --- Logs --------------------------------------------------------------------
def get_logger(nom: str) -> logging.Logger:
    """Logger commun : console et fichier logs/projet.log."""
    logger = logging.getLogger(nom)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fichier = logging.FileHandler(LOGS_DIR / "projet.log", encoding="utf-8")
    fichier.setFormatter(fmt)
    logger.addHandler(fichier)
    logger.propagate = False
    return logger


# --- Environnement et SparkSession -------------------------------------------
def configurer_environnement() -> None:
    """Variables à fixer avant le démarrage de la JVM."""
    # les workers Python doivent utiliser le même interpréteur que le driver (le venv)
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    # fichiers temporaires de Spark (shuffle, spill) dans le projet plutôt que dans %TEMP%
    os.environ["SPARK_LOCAL_DIRS"] = str(SPARK_TMP_DIR)
    if os.name == "nt":
        if not (HADOOP_HOME / "bin" / "winutils.exe").exists():
            raise FileNotFoundError(
                f"winutils.exe introuvable dans {HADOOP_HOME / 'bin'} : voir la section Windows du README"
            )
        os.environ["HADOOP_HOME"] = str(HADOOP_HOME)
        bin_dir = str(HADOOP_HOME / "bin")
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


class RessourcesInsuffisantes(SystemExit):
    """Arrêt volontaire : disque ou RAM sous les seuils fixés."""


def ressources_libres() -> tuple[float, float]:
    """(espace libre sur le disque du projet, RAM disponible), en Go."""
    import psutil
    disque = shutil.disk_usage(PROJET_DIR.anchor).free / 1024 ** 3
    ram = psutil.virtual_memory().available / 1024 ** 3
    return disque, ram


def verifier_ressources(min_disque_go: float = MIN_DISQUE_GO, min_ram_go: float = MIN_RAM_GO) -> None:
    """Arrête le script avec un message clair si le disque ou la RAM sont trop bas."""
    disque, ram = ressources_libres()
    log = get_logger("config")
    problemes = []
    if disque < min_disque_go:
        problemes.append(f"espace libre sur {PROJET_DIR.anchor} : {disque:.1f} Go (minimum {min_disque_go:g} Go, "
                         f"variable AVC_MIN_DISQUE_GO)")
    if ram < min_ram_go:
        problemes.append(f"RAM disponible : {ram:.1f} Go (minimum {min_ram_go:g} Go, variable AVC_MIN_RAM_GO)")
    if problemes:
        message = "Arrêt avant démarrage de Spark, ressources insuffisantes :\n  - " + "\n  - ".join(problemes)
        log.error(message)
        raise RessourcesInsuffisantes(message)
    log.info("Ressources : %.1f Go libres sur %s, %.1f Go de RAM disponible", disque, PROJET_DIR.anchor, ram)


class Surveillance:
    """Fil de surveillance : mesure disque et RAM à intervalle régulier pendant l'exécution.

    Sous un seuil, appelle `action` (par défaut : annule les jobs Spark et interrompt le
    script principal). Garde les minimums observés pour le bilan de fin.
    """

    def __init__(self, periode_s=SURVEILLANCE_PERIODE_S, min_disque_go=MIN_DISQUE_GO, min_ram_go=MIN_RAM_GO,
                 action=None, mesure=None):
        self.periode_s, self.min_disque_go, self.min_ram_go = periode_s, min_disque_go, min_ram_go
        self.action = action or _arret_urgence
        self.mesure = mesure or ressources_libres
        self.disque_min = self.ram_min = float("inf")
        self.alerte = None
        self._stop = threading.Event()
        self._fil = threading.Thread(target=self._boucle, name="surveillance-ressources", daemon=True)

    def demarrer(self) -> "Surveillance":
        self._fil.start()
        return self

    def arreter(self) -> None:
        self._stop.set()
        if self._fil.is_alive():
            self._fil.join(timeout=2 * self.periode_s)

    def controler(self) -> bool:
        """Une mesure ; renvoie False (et déclenche l'action) si un seuil est franchi."""
        disque, ram = self.mesure()
        self.disque_min, self.ram_min = min(self.disque_min, disque), min(self.ram_min, ram)
        problemes = []
        if disque < self.min_disque_go:
            problemes.append(f"disque {disque:.1f} Go < {self.min_disque_go:g} Go")
        if ram < self.min_ram_go:
            problemes.append(f"RAM {ram:.2f} Go < {self.min_ram_go:g} Go")
        if problemes:
            self.alerte = "Ressources sous les seuils pendant l'exécution : " + ", ".join(problemes)
            get_logger("surveillance").error("%s. Arrêt des jobs Spark.", self.alerte)
            self.action(self.alerte)
            return False
        return True

    def _boucle(self) -> None:
        while not self._stop.wait(self.periode_s):
            if not self.controler():
                return


_alerte_surveillance: str | None = None


def _arret_urgence(message: str) -> None:
    """Annule les jobs en cours puis arrête la session.

    Le fil principal n'est pas interrompu : l'appel Spark qu'il attendait échoue de lui-même
    (job annulé, contexte arrêté) et `lancer` transforme cet échec en message clair.
    """
    global _alerte_surveillance
    _alerte_surveillance = message
    if _spark is not None:
        for etape in (_spark.sparkContext.cancelAllJobs, _spark.stop):
            try:
                etape()
            except Exception:   # la session peut déjà être en train de s'arrêter
                pass


def lancer(main) -> None:
    """Point d'entrée des scripts : un arrêt demandé par la surveillance sort proprement (code 2)."""
    try:
        main()
    except BaseException:
        if _alerte_surveillance is None:
            raise
        get_logger("surveillance").error("Script arrêté par la surveillance : %s", _alerte_surveillance)
        stop_spark()
        sys.exit(2)
    stop_spark()   # arrêt explicite, avant la fermeture de l'interpréteur (atexit reste en secours)


def nettoyer_spark_tmp() -> None:
    """Vide spark_tmp (fichiers de shuffle et de spill), y compris ceux d'une exécution interrompue."""
    if not SPARK_TMP_DIR.exists():
        return
    taille = 0
    for f in SPARK_TMP_DIR.rglob("*"):
        try:
            taille += f.stat().st_size if f.is_file() else 0
        except OSError:   # fichier supprimé ou verrouillé pendant le parcours
            pass
    for enfant in SPARK_TMP_DIR.iterdir():
        if enfant.is_dir():
            shutil.rmtree(enfant, ignore_errors=True)
        else:
            enfant.unlink(missing_ok=True)
    if taille:
        get_logger("config").info("spark_tmp nettoyé (%.0f Mo libérés)", taille / 1024 ** 2)


_spark = None
_surveillance: Surveillance | None = None


def get_spark():
    """Retourne l'unique SparkSession du projet (créée au premier appel)."""
    global _spark
    if _spark is not None:
        return _spark
    verifier_ressources()
    configurer_environnement()
    # restes d'une exécution interrompue (aucune autre session Spark du projet ne doit tourner)
    nettoyer_spark_tmp()
    SPARK_TMP_DIR.mkdir(parents=True, exist_ok=True)
    atexit.register(stop_spark)   # arrêt et nettoyage même si le script échoue
    from pyspark.sql import SparkSession

    builder = SparkSession.builder.master(SPARK_MASTER).appName(SPARK_APP_NAME)
    for cle, valeur in SPARK_CONF.items():
        builder = builder.config(cle, valeur)
    _spark = builder.getOrCreate()
    _spark.sparkContext.setLogLevel("ERROR")
    get_logger("config").info(
        "SparkSession %s démarrée (%s, mémoire %s, UI : %s)", _spark.version, SPARK_MASTER, SPARK_DRIVER_MEMORY,
        _spark.sparkContext.uiWebUrl
    )
    global _surveillance
    _surveillance = Surveillance().demarrer()
    return _spark


def stop_spark() -> None:
    """Arrête la surveillance et la session, vide spark_tmp et journalise les minimums observés."""
    global _spark, _surveillance
    if _surveillance is not None:
        _surveillance.arreter()
        if _surveillance.disque_min != float("inf"):
            get_logger("surveillance").info("Minimums pendant l'exécution : disque %.1f Go, RAM %.2f Go",
                                            _surveillance.disque_min, _surveillance.ram_min)
        _surveillance = None
    if _spark is not None:
        try:
            _spark.stop()
        except Exception:   # déjà arrêtée par la surveillance
            pass
        _spark = None
        nettoyer_spark_tmp()
