# Texte d'oral : Fayfa (configuration, données, ingestion, exploration)

Pour chaque bloc : la ligne de code, puis la phrase à dire. Ordre de passage : `config.py`, `run_all.py`, `donnees.py`, `ingestion.py`, `exploration.py`, `outils.py`, puis les tests.

**À dire (ouverture) :** « Je présente la base du projet : la configuration commune, le choix des patients, la transformation des IRM en table Spark, et l'exploration qui justifie la suite. »


## `src/config.py`

**À dire (introduction) :** « Ce fichier sert à regrouper tous les réglages du projet et à créer l'unique session Spark, avec une surveillance de la RAM et du disque. Tous les autres modules l'importent. »

*lignes 1 à 5*

```python
"""Paramètres centralisés du projet et création de l'unique SparkSession.

Tous les chemins sont construits avec pathlib à partir de l'emplacement de ce fichier.
Chaque valeur peut être surchargée par une variable d'environnement (voir le README).
"""
```

**À dire :** « Ici, on rappelle le rôle du fichier : un seul endroit pour les paramètres, et chacun peut être changé par une variable d'environnement sans toucher au code. »

*lignes 17 à 19*

```python
# bigdata/src/config.py -> bigdata/ est la racine du livrable
PROJET_DIR = Path(__file__).resolve().parents[1]
DEPOT_DIR = PROJET_DIR.parent
```

**À dire :** « Ici, on retrouve le dossier du projet à partir de l'emplacement de ce fichier, comme ça le code marche quel que soit le dossier d'où on le lance. »

*lignes 22 à 25*

```python
def _chemin_env(nom: str, defaut: Path) -> Path:
    """Chemin lu dans une variable d'environnement, sinon valeur par défaut."""
    valeur = os.environ.get(nom)
    return Path(valeur).expanduser().resolve() if valeur else defaut
```

**À dire :** « Ici, on lit un chemin dans une variable d'environnement, et sinon on prend la valeur par défaut. Ça permet de pointer vers d'autres données sans modifier le code. »

*lignes 28 à 29*

```python
# Données ATLAS v3 déjà extraites : on les lit sur place, sans copie
ATLAS_DIR = _chemin_env("AVC_ATLAS_DIR", DEPOT_DIR / "data" / "ATLAS3_Training_Raw")
```

**À dire :** « Ici, on indique où sont les IRM d'ATLAS. On les lit sur place, on ne les copie jamais. »

*lignes 31 à 32*

```python
DATA_DIR = PROJET_DIR / "data"
MANIFESTE_PATH = DATA_DIR / "manifeste_patients.csv"
```

**À dire :** « Ici, on définit le dossier des données produites et le manifeste, la liste des 40 patients choisis. »

*lignes 33 à 35*

```python
VOXELS_DIR = DATA_DIR / "voxels"            # table de voxels en Parquet
PATIENTS_DIR = DATA_DIR / "patients"        # infos patients (table statique)
FEATURES_DIR = DATA_DIR / "features"
```

**À dire :** « Ici, on nomme les tables Parquet : les voxels, les infos patients et les features. »

*lignes 36 à 38*

```python
INCOMING_DIR = DATA_DIR / "incoming"        # dossier surveillé par le streaming
STREAMING_DIR = DATA_DIR / "streaming"
CHECKPOINT_DIR = STREAMING_DIR / "checkpoints"
```

**À dire :** « Ici, ce sont les dossiers du streaming : le dossier surveillé où arrivent les IRM, les sorties et les checkpoints. »

*lignes 39 à 42*

```python
MODELS_DIR = PROJET_DIR / "models"
REPORTS_DIR = PROJET_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = PROJET_DIR / "logs"
```

**À dire :** « Ici, on range les modèles, les rapports, les figures et les journaux dans des dossiers séparés. »

*ligne 43*

```python
SPARK_TMP_DIR = DATA_DIR / "spark_tmp"
```

**À dire :** « Ici, on garde les fichiers temporaires de Spark dans le projet, pour pouvoir les mesurer et les vider nous-mêmes. »

*lignes 45 à 46*

```python
# winutils.exe et hadoop.dll (Windows uniquement)
HADOOP_HOME = _chemin_env("HADOOP_HOME", DEPOT_DIR / ".tools" / "hadoop")
```

**À dire :** « Ici, on indique où est winutils.exe, dont Spark a besoin sous Windows pour écrire des fichiers. »

*lignes 49 à 50*

```python
SEED = int(os.environ.get("AVC_SEED", 42))
N_PATIENTS = int(os.environ.get("AVC_N_PATIENTS", 40))
```

**À dire :** « Ici, on fixe la graine 42 et le nombre de patients, 40, pour que tout soit reproductible. »

*lignes 52 à 55*

```python
# Agrégation par blocs (étape 3) : grille commune d'environ 2 mm
TAILLE_BLOC_MM = float(os.environ.get("AVC_TAILLE_BLOC_MM", 2.0))
SEUIL_LESION = float(os.environ.get("AVC_SEUIL_LESION", 0.5))   # label = 1 si frac_lesion >= seuil
SEUIL_CERVEAU = float(os.environ.get("AVC_SEUIL_CERVEAU", 0.5))  # bloc gardé si frac_cerveau >= seuil
```

**À dire :** « Ici, on fixe les règles de l'ingestion : des blocs d'environ 2 mm, un bloc est « lésion » si au moins la moitié de ses voxels le sont, et on le garde s'il contient au moins la moitié de cerveau. »

*lignes 56 à 57*

```python
# nombre de lectures NIfTI simultanées : chaque worker Python peut monter à quelques centaines de Mo
PARALLELISME_NIFTI = int(os.environ.get("AVC_PARALLELISME_NIFTI", 2))
```

**À dire :** « Ici, on limite à 2 le nombre d'IRM lues en même temps. Avec 8 lectures simultanées, un worker Python a été tué faute de mémoire ; avec 2, l'ingestion des 40 patients prend 45 secondes. »

*lignes 59 à 62*

```python
# Garde-fous vérifiés au démarrage de Spark : en dessous, le script s'arrête
MIN_DISQUE_GO = float(os.environ.get("AVC_MIN_DISQUE_GO", 8))   # espace libre sur le disque du projet
MIN_RAM_GO = float(os.environ.get("AVC_MIN_RAM_GO", 1))         # RAM disponible
SURVEILLANCE_PERIODE_S = float(os.environ.get("AVC_SURVEILLANCE_PERIODE_S", 5))  # contrôle pendant l'exécution
```

**À dire :** « Ici, on fixe les seuils de sécurité : on s'arrête sous 8 Go de disque libre ou 1 Go de RAM, avec un contrôle toutes les 5 secondes. »

*lignes 64 à 69*

```python
# Features et découpage (étape 5)
PART_TEST = float(os.environ.get("AVC_PART_TEST", 0.3))            # part des patients en test
N_FOLDS = int(os.environ.get("AVC_N_FOLDS", 3))                    # plis de validation croisée (par patient)
RATIO_SAIN_LESION = float(os.environ.get("AVC_RATIO_SAIN_LESION", 3.0))  # blocs sains gardés par bloc de lésion (train)
# calcul des voisins : "fenetres" ou "explode" (choix justifié par features --comparer-voisinage)
VOISINAGE_METHODE = os.environ.get("AVC_VOISINAGE_METHODE", "fenetres")
```

**À dire :** « Ici, ce sont les réglages du découpage : 30 % des patients en test, 3 plis de validation croisée, 3 blocs sains pour 1 bloc de lésion, et la méthode des fenêtres pour les voisins. »

*lignes 71 à 72*

```python
# Modélisation (étape 6) : "complete" ou "reduite" (une valeur par hyperparamètre, pour les essais)
GRILLE_MODELES = os.environ.get("AVC_GRILLE_MODELES", "complete")
```

**À dire :** « Ici, on choisit la grille d'hyperparamètres : complète pour le vrai calcul, réduite pour un essai rapide. »

*lignes 74 à 77*

```python
# Streaming et monitoring (étapes 8 et 9)
INFOS_PATIENTS_DIR = DATA_DIR / "infos_patients"           # table statique : tous les sujets ATLAS
RESULTATS_STREAMING_DIR = STREAMING_DIR / "segmentations"  # une ligne par IRM segmentée
AGREGATS_STREAMING_DIR = STREAMING_DIR / "agregats"        # agrégats par fenêtre de temps
```

**À dire :** « Ici, on définit la table de tous les sujets ATLAS et les sorties du streaming, utilisées par Anas. »

*lignes 78 à 79*

```python
N_IRM_STREAMING = int(os.environ.get("AVC_N_IRM_STREAMING", 6))       # IRM envoyées par le simulateur
INTERVALLE_ARRIVEE_S = float(os.environ.get("AVC_INTERVALLE_ARRIVEE_S", 8))   # délai réel entre deux arrivées
```

**À dire :** « Ici, le simulateur envoie 6 IRM, une toutes les 8 secondes. »

*lignes 80 à 83*

```python
ECART_EVENEMENTS_MIN = 4             # écart simulé entre deux acquisitions (temps de l'événement)
FENETRE_STREAMING = "10 minutes"     # fenêtre d'agrégation sur le temps de l'acquisition
WATERMARK_STREAMING = "5 minutes"    # retard toléré
DECLENCHEMENT_STREAMING = "5 seconds"
```

**À dire :** « Ici, on fixe le temps du streaming : 4 minutes entre deux acquisitions, des fenêtres de 10 minutes, 5 minutes de retard toléré et un lot toutes les 5 secondes. »

*ligne 84*

```python
SEUIL_ALERTE_ML = float(os.environ.get("AVC_SEUIL_ALERTE_ML", 50))    # lésion prédite jugée volumineuse
```

**À dire :** « Ici, une lésion prédite de 50 mL ou plus déclenche une alerte. »

*lignes 85 à 86*

```python
PROGRESSION_PATH = LOGS_DIR / "streaming_progression.jsonl"
ALERTES_PATH = LOGS_DIR / "alertes.jsonl"
```

**À dire :** « Ici, on nomme les deux journaux du streaming : la progression des lots et les alertes. »

*lignes 88 à 92*

```python
# Motifs des fichiers ATLAS (structure BIDS : <centre>/sub-*/ses-*/anat/)
MOTIF_T1 = "*/sub-*/ses-*/anat/*_desc-brain_T1w.nii.gz"
SUFFIXE_T1 = "_space-orig_desc-brain_T1w.nii.gz"
SUFFIXE_MASQUE = "_space-orig_label-lesion_desc-T1lesion_mask.nii.gz"
SUFFIXE_META = "_metadata.csv"
```

**À dire :** « Ici, on décrit les noms des fichiers ATLAS, qui suivent la structure BIDS : centre, sujet, session, puis le dossier anat. »

*lignes 95 à 96*

```python
SPARK_MASTER = os.environ.get("AVC_SPARK_MASTER", "local[*]")
SPARK_APP_NAME = "segmentation-avc"
```

**À dire :** « Ici, on lance Spark en mode local sur tous les cœurs de la machine, donc 8, et on donne un nom à l'application. »

*lignes 97 à 100*

```python
# en mode local, les tâches tournent dans la JVM du driver : c'est elle qui porte toute la mémoire.
# 6g puis 4g faisaient tomber la RAM libre près de zéro sur une machine de 16 Go dont 3 Go libres
# au repos, et Windows agrandissait alors son fichier d'échange jusqu'à remplir le disque (étape 5)
SPARK_DRIVER_MEMORY = os.environ.get("AVC_DRIVER_MEMORY", "2g")
```

**À dire :** « Ici, on limite la mémoire du driver à 2 Go. En mode local, c'est toute la mémoire de Spark ; avec 6 puis 4 Go, Windows a agrandi son fichier d'échange jusqu'à 27,6 Go et le disque s'est rempli. »

*ligne 101*

```python
SPARK_SHUFFLE_PARTITIONS = int(os.environ.get("AVC_SHUFFLE_PARTITIONS", 16))
```

**À dire :** « Ici, on met 16 partitions de shuffle au lieu de 200. Avec 200 et sans AQE, le même calcul prend 72 secondes contre 5 avec notre réglage. »

*lignes 102 à 104*

```python
SPARK_CONF = {
    "spark.driver.memory": SPARK_DRIVER_MEMORY,
    "spark.sql.shuffle.partitions": str(SPARK_SHUFFLE_PARTITIONS),
```

**À dire :** « Ici, on regroupe tous les réglages Spark dans un dictionnaire, en commençant par la mémoire et les partitions. »

*lignes 105 à 106*

```python
"spark.sql.adaptive.enabled": "true",
"spark.sql.adaptive.coalescePartitions.enabled": "true",
```

**À dire :** « Ici, on active l'exécution adaptative : Spark fusionne les petites partitions après un shuffle. On a mesuré 27 tâches au lieu de 408. »

*lignes 107 à 108*

```python
"spark.sql.execution.arrow.pyspark.enabled": "true",
"spark.sql.execution.arrow.maxRecordsPerBatch": "20000",
```

**À dire :** « Ici, on active Arrow pour les échanges entre Spark et pandas, et on envoie des lots de 20 000 lignes aux workers Python. On n'a pas fait de mesure dédiée sur cette taille de lot. »

*ligne 109*

```python
"spark.sql.session.timeZone": "UTC",
```

**À dire :** « Ici, on force le fuseau UTC. Ça a corrigé un vrai bug du streaming, où les heures étaient décalées d'une heure. »

*lignes 110 à 111*

```python
"spark.sql.warehouse.dir": (DATA_DIR / "spark-warehouse").as_uri(),
"spark.ui.showConsoleProgress": "false",
```

**À dire :** « Ici, on garde le dossier warehouse dans le projet, et on coupe les barres de progression pour avoir des journaux lisibles. »

*lignes 112 à 114*

```python
# trace Python complète si un worker plante
"spark.python.worker.faulthandler.enabled": "true",
"spark.sql.execution.pyspark.udf.faulthandler.enabled": "true",
```

**À dire :** « Ici, on demande une trace Python complète si un worker plante. Notre premier plantage à l'ingestion n'en avait aucune. »

*lignes 119 à 120*

```python
def get_logger(nom: str) -> logging.Logger:
    """Logger commun : console et fichier logs/projet.log."""
```

**À dire :** « Ici, on crée un logger commun, qui écrit à la fois dans la console et dans logs/projet.log. »

*lignes 121 à 123*

```python
logger = logging.getLogger(nom)
if logger.handlers:
    return logger
```

**À dire :** « Ici, si le logger existe déjà, on le renvoie tel quel, sinon chaque message serait écrit en double. »

*lignes 124 à 128*

```python
logger.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
console = logging.StreamHandler(sys.stdout)
console.setFormatter(fmt)
logger.addHandler(console)
```

**À dire :** « Ici, on fixe le niveau et le format : heure, niveau, module, message, et la sortie console. »

*lignes 129 à 132*

```python
LOGS_DIR.mkdir(parents=True, exist_ok=True)
fichier = logging.FileHandler(LOGS_DIR / "projet.log", encoding="utf-8")
fichier.setFormatter(fmt)
logger.addHandler(fichier)
```

**À dire :** « Ici, on ajoute la sortie dans un fichier, en UTF-8 pour les accents. »

*lignes 133 à 134*

```python
logger.propagate = False
return logger
```

**À dire :** « Ici, on empêche la remontée vers le logger racine, pour ne pas avoir de double affichage. »

*lignes 138 à 139*

```python
def configurer_environnement() -> None:
    """Variables à fixer avant le démarrage de la JVM."""
```

**À dire :** « Cette fonction fixe les variables qu'il faut poser avant le démarrage de la machine Java. »

*lignes 140 à 142*

```python
# les workers Python doivent utiliser le même interpréteur que le driver (le venv)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
```

**À dire :** « Ici, on oblige les workers Python à utiliser le même Python que le programme principal, celui du venv qui contient nibabel. »

*lignes 143 à 144*

```python
# fichiers temporaires de Spark (shuffle, spill) dans le projet plutôt que dans %TEMP%
os.environ["SPARK_LOCAL_DIRS"] = str(SPARK_TMP_DIR)
```

**À dire :** « Ici, on dit à Spark d'écrire ses fichiers de shuffle et de débordement dans spark_tmp. »

*lignes 145 à 150*

```python
if os.name == "nt":
    if not (HADOOP_HOME / "bin" / "winutils.exe").exists():
        raise FileNotFoundError(
            f"winutils.exe introuvable dans {HADOOP_HOME / 'bin'} : voir la section Windows du README"
        )
    os.environ["HADOOP_HOME"] = str(HADOOP_HOME)
```

**À dire :** « Ici, sous Windows, on vérifie que winutils.exe est présent, sinon on s'arrête avec un message clair, puis on renseigne HADOOP_HOME. »

*lignes 151 à 153*

```python
bin_dir = str(HADOOP_HOME / "bin")
if bin_dir not in os.environ.get("PATH", ""):
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
```

**À dire :** « Ici, on ajoute le dossier de winutils au PATH s'il n'y est pas déjà. »

*lignes 156 à 157*

```python
class RessourcesInsuffisantes(SystemExit):
    """Arrêt volontaire : disque ou RAM sous les seuils fixés."""
```

**À dire :** « Ici, on définit une exception d'arrêt volontaire, pour dire « ressources insuffisantes » et pas « bug ». »

*lignes 160 à 161*

```python
def ressources_libres() -> tuple[float, float]:
    """(espace libre sur le disque du projet, RAM disponible), en Go."""
```

**À dire :** « Cette fonction mesure l'espace disque libre et la RAM disponible, en gigaoctets. »

*lignes 162 à 165*

```python
import psutil
disque = shutil.disk_usage(PROJET_DIR.anchor).free / 1024 ** 3
ram = psutil.virtual_memory().available / 1024 ** 3
return disque, ram
```

**À dire :** « Ici, on prend l'espace libre du disque du projet avec shutil, et la RAM disponible avec psutil. »

*lignes 168 à 172*

```python
def verifier_ressources(min_disque_go: float = MIN_DISQUE_GO, min_ram_go: float = MIN_RAM_GO) -> None:
    """Arrête le script avec un message clair si le disque ou la RAM sont trop bas."""
    disque, ram = ressources_libres()
    log = get_logger("config")
    problemes = []
```

**À dire :** « Cette fonction vérifie les ressources avant de démarrer Spark, et prépare la liste des problèmes. »

*lignes 173 à 177*

```python
if disque < min_disque_go:
    problemes.append(f"espace libre sur {PROJET_DIR.anchor} : {disque:.1f} Go (minimum {min_disque_go:g} Go, "
                     f"variable AVC_MIN_DISQUE_GO)")
if ram < min_ram_go:
    problemes.append(f"RAM disponible : {ram:.1f} Go (minimum {min_ram_go:g} Go, variable AVC_MIN_RAM_GO)")
```

**À dire :** « Ici, on note un problème si le disque ou la RAM sont sous les seuils, avec la variable à changer dans le message. »

*lignes 178 à 181*

```python
if problemes:
    message = "Arrêt avant démarrage de Spark, ressources insuffisantes :\n  - " + "\n  - ".join(problemes)
    log.error(message)
    raise RessourcesInsuffisantes(message)
```

**À dire :** « Ici, s'il y a un problème, on l'écrit dans le journal et on arrête le script avant même de démarrer Spark. »

*ligne 182*

```python
log.info("Ressources : %.1f Go libres sur %s, %.1f Go de RAM disponible", disque, PROJET_DIR.anchor, ram)
```

**À dire :** « Ici, sinon, on note dans le journal les ressources disponibles au départ. »

*lignes 185 à 190*

```python
class Surveillance:
    """Fil de surveillance : mesure disque et RAM à intervalle régulier pendant l'exécution.

    Sous un seuil, appelle `action` (par défaut : annule les jobs Spark et interrompt le
    script principal). Garde les minimums observés pour le bilan de fin.
    """
```

**À dire :** « Cette classe est le fil de surveillance : il mesure le disque et la RAM à intervalle régulier pendant l'exécution, et agit sous un seuil. »

*lignes 192 à 193*

```python
def __init__(self, periode_s=SURVEILLANCE_PERIODE_S, min_disque_go=MIN_DISQUE_GO, min_ram_go=MIN_RAM_GO,
             action=None, mesure=None):
```

**À dire :** « Ici, le constructeur reçoit la période, les seuils, l'action à faire et la façon de mesurer. On peut les remplacer, ce qui permet de tester la surveillance sans vraie machine pleine. »

*ligne 194*

```python
self.periode_s, self.min_disque_go, self.min_ram_go = periode_s, min_disque_go, min_ram_go
```

**À dire :** « Ici, on garde la période et les deux seuils. »

*lignes 195 à 196*

```python
self.action = action or _arret_urgence
self.mesure = mesure or ressources_libres
```

**À dire :** « Ici, par défaut, l'action est l'arrêt d'urgence et la mesure est celle de la vraie machine. »

*lignes 197 à 198*

```python
self.disque_min = self.ram_min = float("inf")
self.alerte = None
```

**À dire :** « Ici, on prépare les minimums observés et l'éventuel message d'alerte. »

*lignes 199 à 200*

```python
self._stop = threading.Event()
self._fil = threading.Thread(target=self._boucle, name="surveillance-ressources", daemon=True)
```

**À dire :** « Ici, on crée un événement d'arrêt et le fil lui-même, en mode daemon pour qu'il ne bloque pas la sortie du programme. »

*lignes 202 à 204*

```python
def demarrer(self) -> "Surveillance":
    self._fil.start()
    return self
```

**À dire :** « Ici, on démarre le fil et on renvoie l'objet pour pouvoir enchaîner les appels. »

*lignes 206 à 209*

```python
def arreter(self) -> None:
    self._stop.set()
    if self._fil.is_alive():
        self._fil.join(timeout=2 * self.periode_s)
```

**À dire :** « Ici, pour arrêter, on lève l'événement, ce qui réveille le fil tout de suite, puis on l'attend. »

*lignes 211 à 214*

```python
def controler(self) -> bool:
    """Une mesure ; renvoie False (et déclenche l'action) si un seuil est franchi."""
    disque, ram = self.mesure()
    self.disque_min, self.ram_min = min(self.disque_min, disque), min(self.ram_min, ram)
```

**À dire :** « Ici, on fait une mesure et on met à jour les minimums, qu'on écrira à la fin dans le journal. »

*lignes 215 à 219*

```python
problemes = []
if disque < self.min_disque_go:
    problemes.append(f"disque {disque:.1f} Go < {self.min_disque_go:g} Go")
if ram < self.min_ram_go:
    problemes.append(f"RAM {ram:.2f} Go < {self.min_ram_go:g} Go")
```

**À dire :** « Ici, on liste les seuils franchis, disque ou RAM. »

*lignes 220 à 223*

```python
if problemes:
    self.alerte = "Ressources sous les seuils pendant l'exécution : " + ", ".join(problemes)
    get_logger("surveillance").error("%s. Arrêt des jobs Spark.", self.alerte)
    self.action(self.alerte)
```

**À dire :** « Ici, si un seuil est franchi, on écrit l'alerte dans le journal et on déclenche l'action. »

*lignes 224 à 225*

```python
    return False
return True
```

**À dire :** « Ici, on renvoie faux en cas d'alerte et vrai sinon. »

*lignes 227 à 230*

```python
def _boucle(self) -> None:
    while not self._stop.wait(self.periode_s):
        if not self.controler():
            return
```

**À dire :** « Ici, la boucle attend la période, contrôle, et s'arrête à la première alerte. L'attente sur l'événement est interruptible, contrairement à un simple sleep. »

*ligne 233*

```python
_alerte_surveillance: str | None = None
```

**À dire :** « Ici, on garde le message d'alerte au niveau du module, pour savoir ensuite que l'arrêt vient de la surveillance. »

*lignes 236 à 241*

```python
def _arret_urgence(message: str) -> None:
    """Annule les jobs en cours puis arrête la session.

    Le fil principal n'est pas interrompu : l'appel Spark qu'il attendait échoue de lui-même
    (job annulé, contexte arrêté) et `lancer` transforme cet échec en message clair.
    """
```

**À dire :** « Cette fonction est l'arrêt d'urgence : elle annule les jobs puis arrête la session. On n'interrompt pas le fil principal ; c'était notre première version, et elle donnait des erreurs Py4J confuses. »

*lignes 242 à 243*

```python
global _alerte_surveillance
_alerte_surveillance = message
```

**À dire :** « Ici, on mémorise le message d'alerte. »

*lignes 244 à 249*

```python
if _spark is not None:
    for etape in (_spark.sparkContext.cancelAllJobs, _spark.stop):
        try:
            etape()
        except Exception:   # la session peut déjà être en train de s'arrêter
            pass
```

**À dire :** « Ici, on annule tous les jobs puis on arrête la session, en ignorant une erreur si la session est déjà en train de s'arrêter. »

*lignes 252 à 253*

```python
def lancer(main) -> None:
    """Point d'entrée des scripts : un arrêt demandé par la surveillance sort proprement (code 2)."""
```

**À dire :** « Cette fonction est le point d'entrée de tous les scripts. »

*lignes 254 à 255*

```python
try:
    main()
```

**À dire :** « Ici, on lance le programme principal. »

*lignes 256 à 258*

```python
except BaseException:
    if _alerte_surveillance is None:
        raise
```

**À dire :** « Ici, si une erreur arrive et qu'elle ne vient pas de la surveillance, on la laisse remonter telle quelle : on ne cache jamais un vrai bug. »

*lignes 259 à 261*

```python
get_logger("surveillance").error("Script arrêté par la surveillance : %s", _alerte_surveillance)
stop_spark()
sys.exit(2)
```

**À dire :** « Ici, si elle vient de la surveillance, on écrit un message clair, on arrête Spark et on sort avec le code 2. run_all.py sait alors qu'il peut relancer. »

*ligne 262*

```python
stop_spark()   # arrêt explicite, avant la fermeture de l'interpréteur (atexit reste en secours)
```

**À dire :** « Ici, en fin normale, on arrête Spark explicitement : laissé à la fermeture de Python, l'arrêt provoquait une erreur Py4J. »

*lignes 265 à 268*

```python
def nettoyer_spark_tmp() -> None:
    """Vide spark_tmp (fichiers de shuffle et de spill), y compris ceux d'une exécution interrompue."""
    if not SPARK_TMP_DIR.exists():
        return
```

**À dire :** « Cette fonction vide spark_tmp, y compris les restes d'une exécution interrompue. »

*lignes 269 à 274*

```python
taille = 0
for f in SPARK_TMP_DIR.rglob("*"):
    try:
        taille += f.stat().st_size if f.is_file() else 0
    except OSError:   # fichier supprimé ou verrouillé pendant le parcours
        pass
```

**À dire :** « Ici, on calcule la taille à libérer, en ignorant un fichier qui disparaît pendant le parcours. »

*lignes 275 à 279*

```python
for enfant in SPARK_TMP_DIR.iterdir():
    if enfant.is_dir():
        shutil.rmtree(enfant, ignore_errors=True)
    else:
        enfant.unlink(missing_ok=True)
```

**À dire :** « Ici, on supprime chaque dossier et chaque fichier de spark_tmp. »

*lignes 280 à 281*

```python
if taille:
    get_logger("config").info("spark_tmp nettoyé (%.0f Mo libérés)", taille / 1024 ** 2)
```

**À dire :** « Ici, on écrit dans le journal combien de mégaoctets on a libérés. »

*lignes 284 à 285*

```python
_spark = None
_surveillance: Surveillance | None = None
```

**À dire :** « Ici, on garde la session Spark et la surveillance dans deux variables globales : il n'y en a qu'une de chaque. »

*lignes 288 à 292*

```python
def get_spark():
    """Retourne l'unique SparkSession du projet (créée au premier appel)."""
    global _spark
    if _spark is not None:
        return _spark
```

**À dire :** « Cette fonction renvoie l'unique session Spark ; si elle existe déjà, on la renvoie directement. »

*lignes 293 à 294*

```python
verifier_ressources()
configurer_environnement()
```

**À dire :** « Ici, avant tout, on vérifie la RAM et le disque, puis on fixe l'environnement. »

*lignes 295 à 297*

```python
# restes d'une exécution interrompue (aucune autre session Spark du projet ne doit tourner)
nettoyer_spark_tmp()
SPARK_TMP_DIR.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, on vide les restes d'une exécution interrompue et on recrée spark_tmp. »

*ligne 298*

```python
atexit.register(stop_spark)   # arrêt et nettoyage même si le script échoue
```

**À dire :** « Ici, on demande l'arrêt de Spark à la fermeture de Python, même si le script plante. »

*ligne 299*

```python
from pyspark.sql import SparkSession
```

**À dire :** « Ici, on importe pyspark seulement maintenant, après avoir fixé les variables d'environnement. »

*lignes 301 à 303*

```python
builder = SparkSession.builder.master(SPARK_MASTER).appName(SPARK_APP_NAME)
for cle, valeur in SPARK_CONF.items():
    builder = builder.config(cle, valeur)
```

**À dire :** « Ici, on construit la session : mode local, nom de l'application, et tous nos réglages un par un. »

*lignes 304 à 305*

```python
_spark = builder.getOrCreate()
_spark.sparkContext.setLogLevel("ERROR")
```

**À dire :** « Ici, on crée la session, ou on reprend celle qui existe, et on ne garde que les erreurs dans les journaux de Spark. »

*lignes 306 à 309*

```python
get_logger("config").info(
    "SparkSession %s démarrée (%s, mémoire %s, UI : %s)", _spark.version, SPARK_MASTER, SPARK_DRIVER_MEMORY,
    _spark.sparkContext.uiWebUrl
)
```

**À dire :** « Ici, on note la version de Spark, la mémoire et l'adresse de l'interface web. »

*lignes 310 à 312*

```python
global _surveillance
_surveillance = Surveillance().demarrer()
return _spark
```

**À dire :** « Ici, on démarre la surveillance en même temps que la session, et on renvoie la session. »

*lignes 315 à 317*

```python
def stop_spark() -> None:
    """Arrête la surveillance et la session, vide spark_tmp et journalise les minimums observés."""
    global _spark, _surveillance
```

**À dire :** « Cette fonction arrête proprement tout ce qu'on a démarré. »

*lignes 318 à 323*

```python
if _surveillance is not None:
    _surveillance.arreter()
    if _surveillance.disque_min != float("inf"):
        get_logger("surveillance").info("Minimums pendant l'exécution : disque %.1f Go, RAM %.2f Go",
                                        _surveillance.disque_min, _surveillance.ram_min)
    _surveillance = None
```

**À dire :** « Ici, on arrête la surveillance et on écrit les minimums de disque et de RAM observés pendant l'exécution. »

*lignes 324 à 330*

```python
if _spark is not None:
    try:
        _spark.stop()
    except Exception:   # déjà arrêtée par la surveillance
        pass
    _spark = None
    nettoyer_spark_tmp()
```

**À dire :** « Ici, on arrête la session, en ignorant l'erreur si la surveillance l'a déjà arrêtée, puis on vide spark_tmp. »

**À dire (fin du fichier) :** « Avec ce fichier, chaque script démarre Spark de la même façon, et s'arrête proprement si la machine manque de ressources. »


## `run_all.py`

**À dire (introduction) :** « Ce fichier sert à exécuter tout le projet, étape par étape, puis les tests, avec une seule commande. »

*lignes 1 à 13*

```python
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
```

**À dire :** « Ici, on explique les options : tout le projet, une version rapide sur 3 patients, reprendre depuis une étape, une seule étape, sans tests, ou avec des relances. »

*ligne 23*

```python
PROJET = Path(__file__).resolve().parent
```

**À dire :** « Ici, on retrouve le dossier du projet, pour lancer chaque étape au bon endroit. »

*lignes 25 à 35*

```python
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
```

**À dire :** « Ici, on liste les 8 étapes dans l'ordre du pipeline, avec leur module, et on indique celles qui acceptent une limite de patients. »

*lignes 38 à 41*

```python
def executer(commande: list[str], env: dict) -> tuple[int, float]:
    debut = time.perf_counter()
    code = subprocess.call(commande, cwd=PROJET, env=env)
    return code, time.perf_counter() - debut
```

**À dire :** « Ici, on lance une étape dans un processus Python séparé et on mesure sa durée. Un processus par étape, c'est une session Spark à la fois, et la mémoire est rendue au système entre deux étapes. »

*lignes 44 à 45*

```python
def attendre_ram(minimum_go: float, pause_s: int = 30) -> None:
    """Attend que la RAM disponible repasse au-dessus du minimum (après un arrêt par la surveillance)."""
```

**À dire :** « Cette fonction attend que la RAM remonte avant une relance. »

*lignes 46 à 49*

```python
import psutil
while (dispo := psutil.virtual_memory().available / 1024 ** 3) < minimum_go:
    print(f"  RAM disponible {dispo:.2f} Go < {minimum_go} Go, nouvelle vérification dans {pause_s} s", flush=True)
    time.sleep(pause_s)
```

**À dire :** « Ici, tant que la RAM disponible est sous le minimum, on attend 30 secondes et on recommence. »

*lignes 52 à 53*

```python
def executer_avec_relances(commande: list[str], env: dict, relances: int, ram_go: float) -> tuple[int, float]:
    """Relance l'étape si la surveillance l'a arrêtée (code 2) ; les étapes longues reprennent leur point de reprise."""
```

**À dire :** « Cette fonction relance une étape si la surveillance l'a arrêtée, c'est-à-dire si elle sort avec le code 2. »

*lignes 54 à 59*

```python
total = 0.0
for essai in range(relances + 1):
    if essai:
        print(f"  Arrêt par la surveillance, relance {essai}/{relances}", flush=True)
        time.sleep(60)
        attendre_ram(ram_go)
```

**À dire :** « Ici, avant chaque relance, on attend une minute, puis que la RAM revienne à 2,5 Go. »

*lignes 60 à 64*

```python
    code, duree = executer(commande, env)
    total += duree
    if code != 2:
        break
return code, total
```

**À dire :** « Ici, on exécute l'étape, on cumule la durée, et on s'arrête dès que le code n'est plus 2 : réussite ou vraie erreur. Les étapes longues reprennent depuis leur point de reprise. »

*lignes 67 à 68*

```python
def main() -> int:
    noms = [e[0] for e in ETAPES]
```

**À dire :** « Ici, on prend la liste des noms d'étapes pour les options. »

*lignes 69 à 74*

```python
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--depuis", choices=noms, help="première étape à exécuter")
parser.add_argument("--seulement", choices=noms, help="n'exécuter que cette étape")
parser.add_argument("--rapide", action="store_true",
                    help="3 patients et grille réduite : vérifie la chaîne en quelques minutes")
parser.add_argument("--sans-tests", action="store_true", help="ne pas lancer pytest à la fin")
```

**À dire :** « Ici, on déclare les options : première étape, étape unique, mode rapide et sans tests. »

*lignes 75 à 78*

```python
parser.add_argument("--relances", type=int, default=0,
                    help="nombre de relances d'une étape arrêtée par la surveillance (code 2)")
parser.add_argument("--ram-relance", type=float, default=2.5,
                    help="RAM disponible (Go) attendue avant chaque relance")
```

**À dire :** « Ici, on déclare le nombre de relances et la RAM à attendre avant une relance. »

*ligne 79*

```python
args = parser.parse_args()
```

**À dire :** « Ici, on lit les options. »

*lignes 81 à 84*

```python
env = dict(os.environ)
if args.rapide:
    env["AVC_GRILLE_MODELES"] = "reduite"
    env["AVC_N_IRM_STREAMING"] = env.get("AVC_N_IRM_STREAMING", "3")
```

**À dire :** « Ici, en mode rapide, on passe la grille réduite et 3 IRM de streaming par variables d'environnement. »

*lignes 85 à 89*

```python
etapes = ETAPES
if args.seulement:
    etapes = [e for e in ETAPES if e[0] == args.seulement]
elif args.depuis:
    etapes = ETAPES[noms.index(args.depuis):]
```

**À dire :** « Ici, on choisit les étapes à exécuter : toutes, une seule, ou à partir d'une étape. »

*lignes 91 à 96*

```python
bilan = []
for nom, module, limite in etapes:
    commande = [sys.executable, "-m", module]
    if args.rapide and limite:
        commande += ["--limite", "3"]
    print(f"\n=== Étape {nom} : {' '.join(commande[1:])}", flush=True)
```

**À dire :** « Ici, pour chaque étape, on construit la commande python -m module, avec trois patients en mode rapide, et on l'affiche. »

*lignes 97 à 98*

```python
code, duree = executer_avec_relances(commande, env, args.relances, args.ram_relance)
bilan.append((nom, code, duree))
```

**À dire :** « Ici, on exécute l'étape avec les relances et on garde son code et sa durée. »

*lignes 99 à 103*

```python
if code != 0:
    raison = ("arrêt par la surveillance des ressources (disque ou RAM sous les seuils)"
              if code == 2 else f"code de sortie {code}")
    print(f"\nÉchec de l'étape {nom} : {raison}. Voir logs/projet.log.", flush=True)
    break
```

**À dire :** « Ici, à la première étape en échec, on affiche si c'est la surveillance ou une vraie erreur, et on arrête tout. »

*lignes 104 à 109*

```python
else:
    if not args.sans_tests:
        print("\n=== Tests (pytest)", flush=True)
        code, duree = executer_avec_relances([sys.executable, "-m", "pytest"], env, args.relances,
                                             args.ram_relance)
        bilan.append(("tests", code, duree))
```

**À dire :** « Ici, si toutes les étapes ont réussi, on lance pytest, lui aussi avec les relances. »

*lignes 111 à 114*

```python
print("\nRésumé :")
for nom, code, duree in bilan:
    print(f"  {nom:<13} {'ok' if code == 0 else 'ÉCHEC (' + str(code) + ')':<11} {duree / 60:6.1f} min")
return 0 if all(code == 0 for _, code, _ in bilan) else 1
```

**À dire :** « Ici, on affiche un résumé avec le résultat et la durée de chaque étape, et on renvoie 0 seulement si tout a réussi. »

*lignes 117 à 118*

```python
if __name__ == "__main__":
    sys.exit(main())
```

**À dire :** « Ici, on lance le programme et on transmet son code de sortie. »

**À dire (fin du fichier) :** « On lance tout avec python run_all.py --relances 30, et après une coupure, on reprend avec --depuis. »


## `src/donnees.py`

**À dire (introduction) :** « Ce fichier sert à choisir 40 patients parmi les 1 453 sujets d'ATLAS, sans copier les IRM : on écrit seulement un manifeste. »

*lignes 1 à 7*

```python
"""Étape 2 : sélection d'un sous-ensemble de patients ATLAS v3.

Les IRM ne sont pas copiées : on écrit seulement un manifeste (CSV) avec, pour chaque
patient, les chemins relatifs à ATLAS_DIR et les métadonnées utiles pour la suite.

Usage : python -m src.donnees [--n-patients 40] [--seed 42]
"""
```

**À dire :** « Ici, on rappelle le rôle : un manifeste CSV avec les chemins et les métadonnées de chaque patient. »

*ligne 16*

```python
import nibabel as nib
```

**À dire :** « Ici, on importe nibabel, la bibliothèque qui lit le format NIfTI des IRM. »

*ligne 20*

```python
log = config.get_logger("donnees")
```

**À dire :** « Ici, on récupère le logger commun. »

*lignes 23 à 32*

```python
@dataclass
class Patient:
    patient_id: str
    site: str
    t1_rel: str          # chemin relatif à ATLAS_DIR
    masque_rel: str
    jours_post_avc: float | None
    dim_x: int = 0
    dim_y: int = 0
    dim_z: int = 0
```

**À dire :** « Ici, on décrit un patient : identifiant, centre, chemins relatifs de l'IRM et du masque, jours depuis l'AVC, et dimensions. Les chemins relatifs permettent de déplacer les données. »

*lignes 35 à 36*

```python
def lire_metadonnees(chemin: Path) -> dict:
    """Lit le petit CSV de métadonnées fourni avec chaque sujet (une ligne)."""
```

**À dire :** « Cette fonction lit le petit CSV de métadonnées fourni avec chaque sujet. »

*lignes 37 à 38*

```python
if not chemin.exists():
    return {}
```

**À dire :** « Ici, si le fichier n'existe pas, on renvoie un dictionnaire vide au lieu de planter. »

*lignes 39 à 41*

```python
with chemin.open(newline="", encoding="utf-8") as f:
    lignes = list(csv.DictReader(f))
return lignes[0] if lignes else {}
```

**À dire :** « Ici, on lit la ligne du CSV et on la renvoie. »

*lignes 44 à 48*

```python
def _vers_float(valeur: str | None) -> float | None:
    try:
        return float(valeur) if valeur not in (None, "") else None
    except ValueError:
        return None
```

**À dire :** « Ici, on convertit une valeur en nombre, et on renvoie None si elle est vide ou invalide. »

*lignes 51 à 52*

```python
def decouvrir_patients(atlas_dir: Path) -> list[Patient]:
    """Liste les sujets qui ont à la fois une IRM T1 et un masque de lésion."""
```

**À dire :** « Cette fonction liste les sujets qui ont à la fois une IRM T1 et un masque de lésion. »

*lignes 53 à 54*

```python
patients = []
for t1 in sorted(atlas_dir.glob(config.MOTIF_T1)):
```

**À dire :** « Ici, on cherche toutes les IRM T1 avec le motif BIDS, dans un ordre trié. »

*lignes 55 à 56*

```python
prefixe = t1.name.removesuffix(config.SUFFIXE_T1)
masque = t1.with_name(prefixe + config.SUFFIXE_MASQUE)
```

**À dire :** « Ici, on déduit le nom du masque à partir du nom de l'IRM. »

*lignes 57 à 59*

```python
if not masque.exists():
    log.warning("Masque absent pour %s, sujet ignoré", prefixe)
    continue
```

**À dire :** « Ici, un sujet sans masque est ignoré, avec un avertissement. »

*lignes 60 à 61*

```python
meta = lire_metadonnees(t1.with_name(prefixe + config.SUFFIXE_META))
site = meta.get("SITE") or t1.relative_to(atlas_dir).parts[0]
```

**À dire :** « Ici, on lit les métadonnées ; le centre vient du CSV, sinon du nom du dossier. »

*lignes 62 à 68*

```python
patients.append(Patient(
    patient_id=prefixe.split("_")[0],        # sub-r001s001
    site=site,
    t1_rel=t1.relative_to(atlas_dir).as_posix(),
    masque_rel=masque.relative_to(atlas_dir).as_posix(),
    jours_post_avc=_vers_float(meta.get("DAYS_POST_STROKE")),
))
```

**À dire :** « Ici, on crée le patient : l'identifiant est le début du nom de fichier, les chemins sont relatifs au dossier ATLAS. »

*ligne 69*

```python
return patients
```

**À dire :** « Ici, on renvoie la liste complète : 1 453 sujets dans 55 centres. »

*lignes 72 à 73*

```python
def selectionner(patients: list[Patient], n: int, seed: int) -> list[Patient]:
    """Tirage aléatoire reproductible de n patients (indépendant de l'ordre d'entrée)."""
```

**À dire :** « Cette fonction tire n patients au hasard, de façon reproductible. »

*lignes 74 à 75*

```python
if n > len(patients):
    raise ValueError(f"{n} patients demandés mais seulement {len(patients)} disponibles")
```

**À dire :** « Ici, on refuse de tirer plus de patients qu'il n'y en a. »

*lignes 76 à 77*

```python
tries = sorted(patients, key=lambda p: p.patient_id)
choisis = random.Random(seed).sample(tries, n)
```

**À dire :** « Ici, on trie d'abord, puis on tire avec la graine. L'ordre des fichiers dépend du système ; après le tri, seule la graine décide. »

*ligne 78*

```python
return sorted(choisis, key=lambda p: p.patient_id)
```

**À dire :** « Ici, on renvoie les patients choisis, triés. »

*lignes 81 à 82*

```python
def verifier_entetes(patients: list[Patient], atlas_dir: Path) -> list[Patient]:
    """Contrôle léger : lecture des en-têtes NIfTI seulement (pas des volumes)."""
```

**À dire :** « Cette fonction fait un contrôle léger : on lit seulement les en-têtes NIfTI, pas les volumes. »

*lignes 83 à 86*

```python
valides = []
for p in patients:
    t1 = nib.load(atlas_dir / p.t1_rel)
    masque = nib.load(atlas_dir / p.masque_rel)
```

**À dire :** « Ici, nib.load ne lit que l'en-tête ; le volume n'est chargé que si on accède aux données. »

*lignes 87 à 89*

```python
if t1.shape != masque.shape:
    log.warning("%s : dimensions IRM %s et masque %s différentes, exclu", p.patient_id, t1.shape, masque.shape)
    continue
```

**À dire :** « Ici, on exclut un patient si l'IRM et le masque n'ont pas les mêmes dimensions. »

*lignes 90 à 92*

```python
    p.dim_x, p.dim_y, p.dim_z = (int(d) for d in t1.shape)
    valides.append(p)
return valides
```

**À dire :** « Ici, on garde les dimensions et on renvoie les patients valides. »

*lignes 95 à 101*

```python
def ecrire_manifeste(patients: list[Patient], chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(patients[0]).keys()))
        writer.writeheader()
        for p in patients:
            writer.writerow(asdict(p))
```

**À dire :** « Ici, on écrit le manifeste en CSV, une ligne par patient, avec les champs de la classe Patient comme colonnes. »

*lignes 104 à 106*

```python
def lire_manifeste(chemin: Path = config.MANIFESTE_PATH) -> list[dict]:
    with chemin.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
```

**À dire :** « Ici, on relit le manifeste ; les étapes suivantes l'utilisent. »

*lignes 109 à 111*

```python
def preparer_sous_ensemble(n: int = config.N_PATIENTS, seed: int = config.SEED,
                           atlas_dir: Path = config.ATLAS_DIR,
                           sortie: Path = config.MANIFESTE_PATH) -> list[Patient]:
```

**À dire :** « Cette fonction enchaîne tout, avec 40 patients et la graine 42 par défaut. »

*lignes 112 à 114*

```python
log.info("Dossier ATLAS : %s", atlas_dir)
if not atlas_dir.is_dir():
    raise FileNotFoundError(f"Dossier ATLAS introuvable : {atlas_dir} (variable AVC_ATLAS_DIR)")
```

**À dire :** « Ici, on vérifie que le dossier ATLAS existe, sinon message clair avec la variable à régler. »

*lignes 115 à 116*

```python
tous = decouvrir_patients(atlas_dir)
log.info("%d sujets complets trouvés dans %d centres", len(tous), len({p.site for p in tous}))
```

**À dire :** « Ici, on découvre les sujets et on note combien il y en a, et dans combien de centres. »

*lignes 117 à 118*

```python
choisis = verifier_entetes(selectionner(tous, n, seed), atlas_dir)
ecrire_manifeste(choisis, sortie)
```

**À dire :** « Ici, on tire, on vérifie les en-têtes, et on écrit le manifeste. »

*lignes 119 à 122*

```python
log.info("%d patients retenus (seed=%d), %d centres représentés", len(choisis), seed,
         len({p.site for p in choisis}))
log.info("Manifeste écrit : %s", sortie)
return choisis
```

**À dire :** « Ici, on note le résultat : 40 patients de 22 centres. »

*lignes 125 à 130*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Sélection du sous-ensemble de patients")
    parser.add_argument("--n-patients", type=int, default=config.N_PATIENTS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    preparer_sous_ensemble(args.n_patients, args.seed)
```

**À dire :** « Ici, on permet de changer le nombre de patients et la graine en ligne de commande. »

*lignes 133 à 134*

```python
if __name__ == "__main__":
    main()
```

**À dire :** « Ici, le fichier se lance avec python -m src.donnees. On n'utilise pas Spark ici : lire 1 453 en-têtes est rapide en Python. »

**À dire (fin du fichier) :** « On obtient un manifeste de 40 patients, reproductible, qui sert d'entrée à l'ingestion. »


## `src/ingestion.py`

**À dire (introduction) :** « Ce fichier sert à transformer les IRM NIfTI en une table Spark de blocs d'environ 2 mm, écrite en Parquet, puis à vérifier qu'aucune lésion n'est perdue. »

*lignes 1 à 12*

```python
"""Étape 3 : ingestion des IRM NIfTI en table de voxels Parquet.

Chaque patient est lu par un worker (mapInPandas, API Pandas de Spark) avec nibabel.
Le volume est ramené sur une grille d'environ TAILLE_BLOC_MM par agrégation par blocs :
- intensite     = moyenne des voxels du bloc
- frac_cerveau  = proportion de voxels non nuls (l'image fournie est déjà sans crâne)
- frac_lesion   = proportion de voxels de lésion
- label         = 1 si frac_lesion >= SEUIL_LESION
Les blocs hors cerveau sont retirés, sauf s'ils contiennent de la lésion.
La table est écrite en Parquet partitionné par patient_id.

Usage : python -m src.ingestion [--limite 3]
```

**À dire :** « Ici, on résume le principe : chaque patient est lu par un worker avec nibabel, ramené en blocs avec leur intensité moyenne, leur part de cerveau et leur part de lésion, puis écrit en Parquet partitionné par patient. »

*ligne 29*

```python
log = config.get_logger("ingestion")
```

**À dire :** « Ici, on récupère le logger. »

*lignes 31 à 32*

```python
SCHEMA_VOXELS = ("patient_id string, x int, y int, z int, intensite float, "
                 "frac_cerveau float, frac_lesion float, label int")
```

**À dire :** « Ici, on donne le schéma de la table de voxels à l'avance, pour que Spark n'ait pas à le deviner. »

*lignes 33 à 34*

```python
SCHEMA_CONTROLE = ("patient_id string, bloc_x int, bloc_y int, bloc_z int, vol_voxel_mm3 double, "
                   "voxels_par_bloc int, n_lesion_natif long, n_cerveau_natif long, axcodes string")
```

**À dire :** « Ici, c'est le schéma du contrôle : les comptes de voxels d'origine et l'orientation de chaque patient. »

*lignes 37 à 39*

```python
def taille_bloc(zooms, cible_mm: float = config.TAILLE_BLOC_MM) -> tuple[int, int, int]:
    """Nombre de voxels par axe pour obtenir un bloc d'environ cible_mm."""
    return tuple(max(1, round(cible_mm / float(z))) for z in zooms[:3])
```

**À dire :** « Ici, on calcule combien de voxels mettre par bloc sur chaque axe pour faire environ 2 mm : 2 pour des voxels de 1 mm, 4 pour les voxels de 0,5 mm du centre SOOP. »

*lignes 42 à 45*

```python
def _blocs(tranche: np.ndarray, bloc, n_blocs) -> np.ndarray:
    """Moyenne par blocs d'une tranche (X, Y, bz), complétée par des zéros si besoin."""
    bx, by, bz = bloc
    nx, ny = n_blocs
```

**À dire :** « Cette fonction fait la moyenne par blocs d'une tranche de l'IRM. »

*lignes 46 à 47*

```python
pad = [(0, nx * bx - tranche.shape[0]), (0, ny * by - tranche.shape[1]), (0, bz - tranche.shape[2])]
t = np.pad(tranche, pad)
```

**À dire :** « Ici, on complète avec des zéros pour que les dimensions soient des multiples de la taille du bloc. »

*ligne 48*

```python
return t.reshape(nx, bx, ny, by, bz).mean(axis=(1, 3, 4), dtype=np.float64)
```

**À dire :** « Ici, on fait la moyenne par blocs en une seule opération numpy, avec un reshape, sans boucle sur les voxels. »

*lignes 51 à 56*

```python
def agreger_volume(lire_tranche: Callable[[int, int], tuple[np.ndarray, np.ndarray]],
                   forme, bloc, seuil_lesion: float = config.SEUIL_LESION,
                   seuil_cerveau: float = config.SEUIL_CERVEAU) -> pd.DataFrame:
    """Agrège un volume tranche par tranche le long de z pour limiter la mémoire.

    lire_tranche(z0, z1) renvoie (t1, masque) pour les coupes z0..z1-1.
```

**À dire :** « Cette fonction agrège un volume tranche par tranche, le long de l'axe z, pour limiter la mémoire. »

*lignes 58 à 60*

```python
bx, by, bz = bloc
nx, ny, nz = (math.ceil(forme[i] / bloc[i]) for i in range(3))
ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
```

**À dire :** « Ici, on calcule le nombre de blocs sur chaque axe et on prépare les coordonnées de la grille. »

*lignes 61 à 63*

```python
morceaux = []
for k in range(nz):
    t1, masque = lire_tranche(k * bz, min((k + 1) * bz, forme[2]))
```

**À dire :** « Ici, on lit le volume par paquets de coupes. Un volume SOOP fait environ 780 Mo en mémoire, avec environ 3 Go libres sur la machine : on ne peut pas le charger d'un coup. »

*lignes 64 à 67*

```python
t1 = np.asarray(t1, dtype=np.float32)
intensite = _blocs(t1, bloc, (nx, ny))
frac_cerveau = _blocs((t1 > 0).astype(np.float32), bloc, (nx, ny))
frac_lesion = _blocs((np.asarray(masque) > 0).astype(np.float32), bloc, (nx, ny))
```

**À dire :** « Ici, pour chaque bloc, on calcule l'intensité moyenne, la part de voxels non nuls, donc de cerveau, et la part de voxels de lésion. »

*ligne 68*

```python
garde = (frac_cerveau >= seuil_cerveau) | (frac_lesion > 0)
```

**À dire :** « Ici, on garde un bloc s'il contient au moins la moitié de cerveau, ou s'il contient de la lésion, pour ne perdre aucun voxel de lésion. Cette règle utilise le masque : 1 589 blocs sur 7,9 millions sont gardés seulement pour cette raison. »

*lignes 69 à 70*

```python
if not garde.any():
    continue
```

**À dire :** « Ici, si aucun bloc n'est gardé dans cette tranche, on passe à la suivante. »

*lignes 71 à 78*

```python
morceaux.append(pd.DataFrame({
    "x": ix[garde].astype(np.int32),
    "y": iy[garde].astype(np.int32),
    "z": np.full(int(garde.sum()), k, np.int32),
    "intensite": intensite[garde].astype(np.float32),
    "frac_cerveau": frac_cerveau[garde].astype(np.float32),
    "frac_lesion": frac_lesion[garde].astype(np.float32),
}))
```

**À dire :** « Ici, on construit un petit tableau pandas avec les coordonnées et les trois mesures des blocs gardés. »

*lignes 79 à 80*

```python
colonnes = ["x", "y", "z", "intensite", "frac_cerveau", "frac_lesion"]
df = pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame(columns=colonnes)
```

**À dire :** « Ici, on colle toutes les tranches ensemble, ou on renvoie un tableau vide. »

*lignes 81 à 83*

```python
# petite tolérance : les proportions sont calculées en flottant
df["label"] = (df["frac_lesion"] >= seuil_lesion - 1e-6).astype(np.int32)
return df
```

**À dire :** « Ici, le label vaut 1 si au moins la moitié du bloc est de la lésion. La petite tolérance corrige les erreurs d'arrondi des nombres à virgule. »

*lignes 86 à 87*

```python
def lire_patient(t1_path: str, masque_path: str) -> pd.DataFrame:
    """Lit un patient avec nibabel et renvoie ses blocs agrégés."""
```

**À dire :** « Cette fonction lit un patient avec nibabel et renvoie ses blocs. »

*lignes 88 à 90*

```python
# keep_file_open : le gzip reste ouvert, la lecture des tranches successives ne repart pas du début
t1 = nib.load(t1_path, keep_file_open=True)
masque = nib.load(masque_path, keep_file_open=True)
```

**À dire :** « Ici, on ouvre l'IRM et le masque en gardant le fichier ouvert, pour ne pas relire le gzip depuis le début à chaque tranche. »

*ligne 91*

```python
bloc = taille_bloc(t1.header.get_zooms())
```

**À dire :** « Ici, on calcule la taille des blocs à partir de la taille des voxels de ce patient. »

*lignes 93 à 94*

```python
def lire_tranche(z0, z1):
    return t1.dataobj[:, :, z0:z1], masque.dataobj[:, :, z0:z1]
```

**À dire :** « Ici, dataobj permet de lire seulement les coupes demandées, sans charger tout le volume. »

*ligne 96*

```python
return agreger_volume(lire_tranche, t1.shape, bloc)
```

**À dire :** « Ici, on lance l'agrégation tranche par tranche. »

*lignes 99 à 100*

```python
def _udf_voxels(lots: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """Fonction exécutée par les workers : un lot = un ou plusieurs patients du manifeste."""
```

**À dire :** « Cette fonction est exécutée par les workers Spark : elle reçoit des lots de lignes du manifeste. »

*lignes 101 à 103*

```python
for lot in lots:
    for p in lot.itertuples():
        df = lire_patient(p.t1_path, p.masque_path)
```

**À dire :** « Ici, pour chaque patient du lot, on lit ses blocs. »

*lignes 104 à 105*

```python
df.insert(0, "patient_id", p.patient_id)
yield df
```

**À dire :** « Ici, on ajoute l'identifiant du patient et on renvoie ses blocs avec yield, un patient à la fois. »

*ligne 106*

```python
del df   # libère le patient avant de lire le suivant
```

**À dire :** « Ici, on libère la mémoire du patient avant de lire le suivant. »

*lignes 109 à 110*

```python
def _udf_controle(lots: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """Compte les voxels de lésion et de cerveau dans le volume d'origine (référence du contrôle)."""
```

**À dire :** « Cette fonction compte, dans le volume d'origine, les voxels de lésion et de cerveau : c'est la référence du contrôle. »

*lignes 111 à 113*

```python
for lot in lots:
    lignes = []
    for p in lot.itertuples():
```

**À dire :** « Ici, on parcourt les patients du lot. »

*lignes 114 à 116*

```python
t1 = nib.load(p.t1_path, keep_file_open=True)
zooms = t1.header.get_zooms()[:3]
bloc = taille_bloc(zooms)
```

**À dire :** « Ici, on lit l'en-tête pour avoir la taille des voxels et des blocs. »

*ligne 117*

```python
n_lesion = int(np.count_nonzero(np.asarray(nib.load(p.masque_path).dataobj) > 0))
```

**À dire :** « Ici, on compte les voxels de lésion du masque d'origine. »

*lignes 118 à 120*

```python
# comptage par tranches de 32 coupes : les volumes SOOP font près de 800 Mo en mémoire
n_cerveau = sum(int(np.count_nonzero(t1.dataobj[:, :, z:z + 32] > 0))
                for z in range(0, t1.shape[2], 32))
```

**À dire :** « Ici, on compte les voxels de cerveau par paquets de 32 coupes, parce que les volumes SOOP sont trop gros pour être chargés d'un coup. »

*ligne 121*

```python
axcodes = "".join(nib.aff2axcodes(t1.affine))   # ex. "LAS" : orientation des axes de la grille
```

**À dire :** « Ici, on lit l'orientation des axes, par exemple LAS ou RAS. Les centres ne rangent pas les volumes dans le même sens. »

*lignes 122 à 124*

```python
    lignes.append((p.patient_id, *bloc, float(np.prod(zooms)), int(np.prod(bloc)), n_lesion, n_cerveau,
                   axcodes))
yield pd.DataFrame(lignes, columns=[c.split()[0] for c in SCHEMA_CONTROLE.split(", ")])
```

**À dire :** « Ici, on renvoie une ligne de contrôle par patient. »

*lignes 127 à 128*

```python
def manifeste_spark(spark, patients: list[dict], atlas_dir: Path,
                    parallelisme: int = config.PARALLELISME_NIFTI):
```

**À dire :** « Cette fonction transforme le manifeste en DataFrame Spark, découpé en un nombre choisi de partitions. »

*lignes 129 à 134*

```python
"""DataFrame du manifeste découpé en `parallelisme` partitions.

Le nombre de partitions borne le nombre de workers qui lisent des NIfTI en même temps
(avec 8 lectures simultanées, la machine de test manquait de RAM). Les patients sont
distribués en alternance pour ne pas regrouper les gros volumes d'un même centre.
"""
```

**À dire :** « Ici, on explique pourquoi : le nombre de partitions limite le nombre d'IRM lues en même temps, et on répartit les patients en alternance. »

*ligne 135*

```python
lignes = [(p["patient_id"], str(atlas_dir / p["t1_rel"]), str(atlas_dir / p["masque_rel"])) for p in patients]
```

**À dire :** « Ici, on prépare pour chaque patient son identifiant et ses deux chemins complets. »

*ligne 136*

```python
n = max(1, min(parallelisme, len(lignes)))
```

**À dire :** « Ici, on prend 2 partitions, sans dépasser le nombre de patients. »

*ligne 137*

```python
groupes = [lignes[k::n] for k in range(n)]   # la partition k reçoit lignes[k::n]
```

**À dire :** « Ici, on distribue les patients en alternance : la partition k reçoit le patient k, puis k plus n, et ainsi de suite. Les gros volumes d'un même centre se suivent dans le manifeste ; en morceaux contigus, ils seraient tombés dans la même partition. »

*ligne 138*

```python
rdd = spark.sparkContext.parallelize(range(n), numSlices=n).flatMap(lambda k: groupes[k])
```

**À dire :** « Ici, on crée exactement n partitions, et chacune produit sa liste de patients. Un repartition aurait ajouté un shuffle sans garantir cette répartition. »

*ligne 139*

```python
return spark.createDataFrame(rdd, "patient_id string, t1_path string, masque_path string")
```

**À dire :** « Ici, on en fait un DataFrame avec un schéma explicite. »

*lignes 142 à 144*

```python
def ingerer(spark, patients: list[dict], atlas_dir: Path = config.ATLAS_DIR,
            sortie: Path = config.VOXELS_DIR) -> None:
    """Lit les NIfTI en parallèle et écrit la table de voxels partitionnée par patient."""
```

**À dire :** « Cette fonction lit les IRM en parallèle et écrit la table de voxels. »

*ligne 145*

```python
manifeste = manifeste_spark(spark, patients, atlas_dir)
```

**À dire :** « Ici, on crée le manifeste en deux partitions. »

*ligne 146*

```python
voxels = manifeste.mapInPandas(_udf_voxels, SCHEMA_VOXELS)
```

**À dire :** « Ici, mapInPandas envoie chaque partition à un worker Python, qui lit les IRM avec nibabel et renvoie des tableaux pandas. C'est une transformation sans shuffle. On l'utilise parce que Spark ne sait pas lire le NIfTI. »

*lignes 147 à 149*

```python
(voxels.write.mode("overwrite")
    .partitionBy("patient_id")
    .parquet(str(sortie)))
```

**À dire :** « Ici, l'écriture déclenche le calcul. On écrit en Parquet, partitionné par patient : un dossier par patient. Un filtre sur un patient ne lit alors qu'un dossier, 3 tâches au lieu de 17 d'après nos mesures. »

*lignes 152 à 159*

```python
def controler_lesions(spark, patients: list[dict], atlas_dir: Path = config.ATLAS_DIR,
                      voxels_dir: Path = config.VOXELS_DIR) -> pd.DataFrame:
    """Compare, par patient, la lésion d'origine et la lésion après agrégation.

    - lesion_reconstituee = somme(frac_lesion) x voxels_par_bloc : doit retrouver exactement
      le nombre de voxels de lésion d'origine (aucune perte par le filtrage)
    - n_blocs_label1 : nombre de blocs étiquetés lésion ; 0 alors que la lésion existe = lésion disparue
    """
```

**À dire :** « Cette fonction compare, pour chaque patient, la lésion d'origine et la lésion après agrégation. Si la somme des parts de lésion fois le nombre de voxels par bloc ne redonne pas le compte d'origine, on a perdu quelque chose. »

*ligne 160*

```python
natif = manifeste_spark(spark, patients, atlas_dir).mapInPandas(_udf_controle, SCHEMA_CONTROLE)
```

**À dire :** « Ici, on calcule les comptes d'origine avec un mapInPandas, comme pour l'ingestion. »

*lignes 161 à 162*

```python
natif.createOrReplaceTempView("natif")
spark.read.parquet(str(voxels_dir)).createOrReplaceTempView("voxels")
```

**À dire :** « Ici, on enregistre les deux tables comme vues pour les interroger en SQL. »

*lignes 163 à 171*

```python
resultat = spark.sql("""
    WITH agrege AS (
        SELECT patient_id,
               COUNT(*)                                   AS n_blocs,
               SUM(label)                                 AS n_blocs_label1,
               SUM(CASE WHEN frac_lesion > 0 THEN 1 END)  AS n_blocs_touches,
               SUM(frac_lesion)                           AS somme_frac
        FROM voxels GROUP BY patient_id
    )
```

**À dire :** « Ici, une requête Spark SQL agrège la table de blocs par patient : nombre de blocs, blocs étiquetés lésion, blocs touchés, et somme des parts de lésion. C'est un group by, donc un shuffle. »

*lignes 172 à 174*

```python
SELECT n.patient_id, n.axcodes, n.bloc_x, n.bloc_y, n.bloc_z,
       n.n_cerveau_natif, a.n_blocs,
       n.n_lesion_natif,
```

**À dire :** « Ici, on sélectionne l'orientation, la taille des blocs et les comptes. »

*ligne 175*

```python
CAST(ROUND(a.somme_frac * n.voxels_par_bloc) AS LONG)         AS lesion_reconstituee,
```

**À dire :** « Ici, on reconstitue le nombre de voxels de lésion à partir des blocs. »

*lignes 176 à 177*

```python
COALESCE(a.n_blocs_touches, 0)                                 AS n_blocs_touches,
COALESCE(a.n_blocs_label1, 0)                                  AS n_blocs_label1,
```

**À dire :** « Ici, coalesce remplace un vide par zéro pour un patient sans aucun bloc touché. »

*lignes 178 à 181*

```python
ROUND(n.voxels_par_bloc * n.vol_voxel_mm3, 4)                  AS vol_bloc_mm3,
ROUND(n.n_lesion_natif * n.vol_voxel_mm3 / 1000, 2)            AS vol_lesion_avant_ml,
ROUND(COALESCE(a.n_blocs_label1, 0) * n.voxels_par_bloc * n.vol_voxel_mm3 / 1000, 2)
                                                               AS vol_lesion_apres_ml
```

**À dire :** « Ici, on calcule le volume d'un bloc, et le volume de lésion avant et après agrégation, en millilitres. »

*lignes 182 à 184*

```python
    FROM natif n LEFT JOIN agrege a ON n.patient_id = a.patient_id
    ORDER BY n.patient_id
""").toPandas()   # une ligne par patient : petit résultat
```

**À dire :** « Ici, une jointure gauche garde tous les patients, même absents de la table de blocs. On ramène le résultat en pandas : c'est seulement 40 lignes. »

*lignes 185 à 188*

```python
ecart = (resultat["lesion_reconstituee"] - resultat["n_lesion_natif"]).abs()
resultat["statut"] = np.select(
    [resultat["n_lesion_natif"] == 0, ecart > 0, resultat["n_blocs_label1"] == 0],
    ["sans lésion", "PERTE", "DISPARUE au seuil"], default="ok")
```

**À dire :** « Ici, on donne un statut : PERTE si le compte diffère, DISPARUE si la lésion existe mais qu'aucun bloc n'atteint le seuil. Sur nos 40 patients, l'écart est nul partout et aucune lésion ne disparaît. »

*ligne 189*

```python
return resultat
```

**À dire :** « Ici, on renvoie le tableau de contrôle. »

*lignes 192 à 197*

```python
def orientation(axcodes: str) -> dict:
    """Indice de l'axe de grille pour chaque direction anatomique, et sens (+1 vers A ou S).

    "LAS" -> gauche-droite sur l'axe 0, antéro-postérieur sur l'axe 1 (vers A), inféro-supérieur
    sur l'axe 2 (vers S).
    """
```

**À dire :** « Cette fonction traduit l'orientation, par exemple LAS, en axe et en sens pour chaque direction anatomique. Yosra en a besoin pour la symétrie gauche-droite. »

*ligne 198*

```python
paires = {"lr": "LR", "ap": "PA", "is": "IS"}   # 2e lettre = sens positif
```

**À dire :** « Ici, pour chaque direction, la deuxième lettre donne le sens positif. »

*lignes 199 à 203*

```python
res = {}
for nom, lettres in paires.items():
    axe = next(i for i, c in enumerate(axcodes) if c in lettres)
    res[f"axe_{nom}"] = axe
    res[f"sens_{nom}"] = 1 if axcodes[axe] == lettres[1] else -1
```

**À dire :** « Ici, on trouve sur quel axe se trouve chaque direction, et si l'axe va dans le bon sens. »

*ligne 204*

```python
return res
```

**À dire :** « Ici, on renvoie le résultat. »

*lignes 207 à 209*

```python
def ecrire_table_patients(spark, patients: list[dict], controle: pd.DataFrame,
                          sortie: Path = config.PATIENTS_DIR) -> None:
    """Table statique des infos patients (centre, délai, orientation, taille des blocs, volume de lésion)."""
```

**À dire :** « Cette fonction écrit la table statique des infos patients. »

*lignes 210 à 211*

```python
infos = pd.DataFrame(patients)[["patient_id", "site", "jours_post_avc"]]
infos["jours_post_avc"] = pd.to_numeric(infos["jours_post_avc"], errors="coerce")
```

**À dire :** « Ici, on prend le centre et le délai depuis l'AVC, converti en nombre. »

*lignes 212 à 214*

```python
colonnes = ["patient_id", "axcodes", "bloc_x", "bloc_y", "bloc_z", "vol_bloc_mm3", "n_lesion_natif",
            "vol_lesion_avant_ml"]
table = infos.merge(controle[colonnes], on="patient_id").rename(columns={"vol_lesion_avant_ml": "vol_lesion_ml"})
```

**À dire :** « Ici, on ajoute l'orientation, la taille des blocs et le volume de lésion issus du contrôle. »

*ligne 215*

```python
table = pd.concat([table, pd.DataFrame([orientation(a) for a in table["axcodes"]])], axis=1)
```

**À dire :** « Ici, on ajoute les colonnes d'orientation calculées pour chaque patient. »

*lignes 216 à 217*

```python
spark.createDataFrame(table).coalesce(1).write.mode("overwrite").parquet(str(sortie))
log.info("Table patients écrite (%d lignes) : %s", len(table), sortie)
```

**À dire :** « Ici, on écrit cette petite table en un seul fichier Parquet ; coalesce(1) regroupe les partitions sans shuffle. »

*lignes 220 à 224*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion des IRM en table de voxels Parquet")
    parser.add_argument("--limite", type=int, default=None, help="ne traiter que les N premiers patients")
    parser.add_argument("--controle-seul", action="store_true", help="refaire seulement le contrôle des lésions")
    args = parser.parse_args()
```

**À dire :** « Ici, on déclare les options : limiter le nombre de patients, ou refaire seulement le contrôle. »

*lignes 226 à 228*

```python
patients = lire_manifeste()
if args.limite:
    patients = patients[:args.limite]
```

**À dire :** « Ici, on lit le manifeste et on applique la limite si elle est demandée. »

*lignes 229 à 230*

```python
log.info("Ingestion de %d patients (bloc %.1f mm, seuil lésion %.2f, seuil cerveau %.2f)",
         len(patients), config.TAILLE_BLOC_MM, config.SEUIL_LESION, config.SEUIL_CERVEAU)
```

**À dire :** « Ici, on note les paramètres utilisés dans le journal. »

*ligne 232*

```python
spark = config.get_spark()
```

**À dire :** « Ici, on récupère la session Spark. »

*lignes 233 à 236*

```python
if not args.controle_seul:
    debut = time.perf_counter()
    ingerer(spark, patients)
    log.info("Table de voxels écrite en %.1f s : %s", time.perf_counter() - debut, config.VOXELS_DIR)
```

**À dire :** « Ici, on lance l'ingestion et on mesure sa durée : 45 secondes pour les 40 patients. »

*lignes 238 à 239*

```python
voxels = spark.read.parquet(str(config.VOXELS_DIR))
log.info("%d blocs au total, %d patients", voxels.count(), voxels.select("patient_id").distinct().count())
```

**À dire :** « Ici, on relit la table et on compte : 7 931 189 blocs pour 40 patients. Les deux count sont des actions. »

*lignes 241 à 244*

```python
controle = controler_lesions(spark, patients)
config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
chemin = config.REPORTS_DIR / "controle_lesions_ingestion.csv"
controle.to_csv(chemin, index=False)
```

**À dire :** « Ici, on lance le contrôle et on l'écrit en CSV. »

*lignes 245 à 247*

```python
with pd.option_context("display.width", 200, "display.max_columns", 20):
    log.info("Contrôle des lésions avant / après agrégation :\n%s", controle.to_string(index=False))
log.info("Contrôle écrit : %s", chemin)
```

**À dire :** « Ici, on affiche le tableau de contrôle dans le journal. »

*ligne 248*

```python
ecrire_table_patients(spark, patients, controle)
```

**À dire :** « Ici, on écrit la table des infos patients. »

*lignes 250 à 251*

```python
pertes = controle[controle["statut"] == "PERTE"]
disparues = controle[controle["statut"] == "DISPARUE au seuil"]
```

**À dire :** « Ici, on cherche les patients en perte ou en lésion disparue. »

*lignes 252 à 253*

```python
if len(pertes):
    raise RuntimeError(f"Voxels de lésion perdus pendant l'agrégation : {list(pertes.patient_id)}")
```

**À dire :** « Ici, une perte de lésion arrête le script avec une erreur : on ne continue pas sur des données fausses. »

*lignes 254 à 258*

```python
if len(disparues):
    log.warning("Lésion sans aucun bloc label=1 au seuil %.2f : %s",
                config.SEUIL_LESION, list(disparues.patient_id))
else:
    log.info("Aucune lésion perdue ni disparue")
```

**À dire :** « Ici, une lésion disparue au seuil donne un avertissement, sinon on note que tout va bien. »

*ligne 259*

```python
config.stop_spark()
```

**À dire :** « Ici, on arrête Spark. »

*lignes 262 à 263*

```python
if __name__ == "__main__":
    config.lancer(main)
```

**À dire :** « Ici, on lance le script par config.lancer, pour un arrêt propre en cas de manque de ressources. »

**À dire (fin du fichier) :** « On obtient 7 931 189 blocs dans 24 Mo de Parquet, et la preuve qu'aucun voxel de lésion n'a été perdu. »


## `src/exploration.py`

**À dire (introduction) :** « Ce fichier sert à explorer la table de blocs avec Spark SQL : déséquilibre des classes, taille des lésions et écarts d'intensité entre centres. Il ne ramène que des agrégats. »

*lignes 1 à 11*

```python
"""Étape 4 : exploration de la table de voxels avec Spark SQL.

- déséquilibre des classes (blocs sains / lésion), global et par patient
- taille des lésions
- distribution des intensités, en particulier les écarts entre centres
  (ces écarts justifient la normalisation par patient de l'étape 5)

Seuls des agrégats (quelques centaines de lignes au plus) sont ramenés côté driver.
Les figures vont dans reports/figures, les tableaux dans reports/.

Usage : python -m src.exploration
```

**À dire :** « Ici, on résume ce qu'on mesure, et on rappelle que seuls des agrégats de quelques centaines de lignes reviennent au programme principal. »

*lignes 18 à 20*

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```

**À dire :** « Ici, on choisit le mode Agg de matplotlib : on écrit des images sans ouvrir de fenêtre. »

*ligne 27*

```python
log = config.get_logger("exploration")
```

**À dire :** « Ici, on récupère le logger. »

*lignes 29 à 31*

```python
# couleurs (palette de référence, slots 1 à 3) et encres de texte
BLEU, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXTE, TEXTE_2, GRILLE = "#191919", "#666666", "#e5e5e5"
```

**À dire :** « Ici, on définit les couleurs, réutilisées par tous les modules pour un style commun. »

*lignes 32 à 35*

```python
CENTRES_HISTO = 3          # au plus 3 centres superposés sur un même histogramme
LARGEUR_BIN_LOG = 0.04     # largeur des classes sur log10(intensité)
LARGEUR_BIN_Z = 0.1        # largeur des classes sur le z-score
Z_MAX = 5.0
```

**À dire :** « Ici, on fixe les réglages des histogrammes : au plus 3 centres par graphique, la largeur des classes et la limite des z-scores. »

*lignes 38 à 39*

```python
def style_axes(ax) -> None:
    """Axes discrets : grille légère, pas de cadre haut et droit."""
```

**À dire :** « Cette fonction donne un style discret aux graphiques. »

*lignes 40 à 46*

```python
for cote in ("top", "right"):
    ax.spines[cote].set_visible(False)
for cote in ("left", "bottom"):
    ax.spines[cote].set_color(TEXTE_2)
ax.tick_params(colors=TEXTE_2, labelcolor=TEXTE)
ax.grid(axis="y", color=GRILLE, linewidth=0.8)
ax.set_axisbelow(True)
```

**À dire :** « Ici, on enlève les bords du haut et de droite, on éclaircit les axes et on met une grille légère derrière les barres. »

*lignes 49 à 51*

```python
def enregistrer_vues(spark) -> None:
    spark.read.parquet(str(config.VOXELS_DIR)).createOrReplaceTempView("voxels")
    spark.read.parquet(str(config.PATIENTS_DIR)).createOrReplaceTempView("patients")
```

**À dire :** « Ici, on enregistre la table de voxels et la table des patients comme vues SQL. »

*lignes 52 à 57*

```python
# blocs de cerveau : ceux qui servent aux statistiques d'intensité
spark.sql(f"""
    CREATE OR REPLACE TEMP VIEW cerveau AS
    SELECT v.*, p.site FROM voxels v JOIN patients p ON v.patient_id = p.patient_id
    WHERE v.frac_cerveau >= {config.SEUIL_CERVEAU} AND v.intensite > 0
""")
```

**À dire :** « Ici, on crée la vue cerveau : les blocs de cerveau avec le centre du patient, par une jointure SQL. Elle sert aux statistiques d'intensité. »

*lignes 61 à 62*

```python
def desequilibre(spark) -> tuple[pd.DataFrame, pd.DataFrame]:
    glob = spark.sql("SELECT label, COUNT(*) AS n_blocs FROM voxels GROUP BY label ORDER BY label").toPandas()
```

**À dire :** « Ici, on compte les blocs par label. Résultat : 2,01 % de lésion, 49 blocs sains pour 1. »

*lignes 63 à 72*

```python
par_patient = spark.sql("""
    SELECT v.patient_id, p.site,
           COUNT(*)                     AS n_blocs,
           SUM(v.label)                 AS n_blocs_lesion,
           ROUND(100 * AVG(v.label), 3) AS pct_lesion,
           p.vol_lesion_ml
    FROM voxels v JOIN patients p ON v.patient_id = p.patient_id
    GROUP BY v.patient_id, p.site, p.vol_lesion_ml
    ORDER BY pct_lesion
""").toPandas()
```

**À dire :** « Ici, par patient, on calcule le nombre de blocs, le nombre de blocs de lésion et leur pourcentage. La part de lésion va de 0,001 % à 23 % selon le patient. »

*ligne 73*

```python
return glob, par_patient
```

**À dire :** « Ici, on renvoie les deux tableaux. »

*lignes 76 à 77*

```python
def classes_taille(spark) -> pd.DataFrame:
    """Répartition des lésions par classe de volume."""
```

**À dire :** « Cette fonction répartit les patients en classes de volume de lésion. »

*lignes 78 à 87*

```python
return spark.sql("""
    SELECT CASE WHEN vol_lesion_ml < 1   THEN '1. < 1 mL'
                WHEN vol_lesion_ml < 10  THEN '2. 1-10 mL'
                WHEN vol_lesion_ml < 50  THEN '3. 10-50 mL'
                ELSE                          '4. >= 50 mL' END AS classe,
           COUNT(*) AS n_patients,
           ROUND(MIN(vol_lesion_ml), 2) AS min_ml,
           ROUND(MAX(vol_lesion_ml), 2) AS max_ml
    FROM patients GROUP BY 1 ORDER BY 1
""").toPandas()
```

**À dire :** « Ici, un CASE WHEN classe les patients : moins de 1 mL, 1 à 10, 10 à 50, et 50 mL ou plus. On obtient 9, 12, 14 et 5 patients ; ces classes servent ensuite à équilibrer le découpage. »

*lignes 90 à 91*

```python
def intensite_par_patient(spark) -> pd.DataFrame:
    """Quantiles approchés de l'intensité brute par patient (blocs de cerveau)."""
```

**À dire :** « Cette fonction calcule les quantiles d'intensité de chaque patient. »

*lignes 92 à 97*

```python
df = spark.sql("""
    SELECT patient_id, site,
           percentile_approx(intensite, array(0.05, 0.25, 0.5, 0.75, 0.95), 2000) AS q,
           AVG(intensite) AS moyenne, STDDEV(intensite) AS ecart_type, COUNT(*) AS n_blocs
    FROM cerveau GROUP BY patient_id, site
""").toPandas()
```

**À dire :** « Ici, on utilise percentile_approx : un quantile exact demanderait de trier toute la colonne, l'approximation se calcule en une passe. »

*lignes 98 à 99*

```python
q = pd.DataFrame(df.pop("q").tolist(), columns=["p05", "p25", "mediane", "p75", "p95"])
return pd.concat([df, q], axis=1).sort_values(["site", "mediane"]).reset_index(drop=True)
```

**À dire :** « Ici, on éclate la liste des quantiles en colonnes et on trie par centre. »

*lignes 102 à 103*

```python
def cerveau_zscore(spark):
    """Aperçu de l'étape 5 : z-score par patient (statistiques jointes en broadcast)."""
```

**À dire :** « Cette fonction donne un aperçu de la normalisation de l'étape suivante : un z-score par patient. »

*lignes 104 à 105*

```python
cerveau = spark.table("cerveau")
stats = cerveau.groupBy("patient_id").agg(F.avg("intensite").alias("mu"), F.stddev("intensite").alias("sigma"))
```

**À dire :** « Ici, on calcule la moyenne et l'écart-type de chaque patient : 40 lignes. »

*lignes 106 à 107*

```python
return (cerveau.join(F.broadcast(stats), "patient_id")
        .withColumn("z", (F.col("intensite") - F.col("mu")) / F.col("sigma")))
```

**À dire :** « Ici, on joint ces statistiques en broadcast : la petite table est copiée partout et la grande ne bouge pas. Puis on calcule le z-score. »

*lignes 110 à 114*

```python
def zscore_par_patient(spark) -> pd.DataFrame:
    df = (cerveau_zscore(spark).groupBy("patient_id", "site")
          .agg(F.percentile_approx("z", [0.05, 0.25, 0.5, 0.75, 0.95], 2000).alias("q")).toPandas())
    q = pd.DataFrame(df.pop("q").tolist(), columns=["p05", "p25", "mediane", "p75", "p95"])
    return pd.concat([df, q], axis=1)
```

**À dire :** « Ici, on calcule les quantiles du z-score par patient, pour comparer avant et après normalisation. »

*lignes 117 à 118*

```python
def resume_centres(spark) -> pd.DataFrame:
    """Par centre : médiane et quantiles de l'intensité brute."""
```

**À dire :** « Cette fonction résume l'intensité par centre. »

*lignes 119 à 126*

```python
df = spark.sql("""
    SELECT site, COUNT(DISTINCT patient_id) AS n_patients, COUNT(*) AS n_blocs,
           percentile_approx(intensite, array(0.05, 0.5, 0.95), 2000) AS q,
           ROUND(AVG(intensite), 1) AS moyenne
    FROM cerveau GROUP BY site
""").toPandas()
q = pd.DataFrame(df.pop("q").tolist(), columns=["p05", "mediane", "p95"])
return pd.concat([df, q], axis=1).sort_values("mediane").reset_index(drop=True)
```

**À dire :** « Ici, par centre, on compte les patients et les blocs et on calcule les quantiles de l'intensité brute. »

*lignes 129 à 134*

```python
def centres_principaux(spark, n: int = CENTRES_HISTO) -> list[str]:
    lignes = spark.sql(f"""
        SELECT site FROM patients GROUP BY site
        ORDER BY COUNT(*) DESC, site LIMIT {n}
    """).collect()   # n lignes
    return [r.site for r in lignes]
```

**À dire :** « Ici, on trouve les 3 centres qui ont le plus de patients, pour les histogrammes. »

*lignes 137 à 138*

```python
def histogramme(df, valeur: str, largeur: float, groupe: str) -> pd.DataFrame:
    """Histogramme calculé dans Spark (comptes par classe), normalisé en densité côté driver."""
```

**À dire :** « Cette fonction calcule un histogramme dans Spark. »

*lignes 139 à 140*

```python
h = (df.withColumn("bin", F.floor(F.col(valeur) / largeur))
       .groupBy(groupe, "bin").count().toPandas())
```

**À dire :** « Ici, floor de la valeur divisée par la largeur donne le numéro de classe, puis on compte par groupe et par classe. Seuls ces comptes reviennent en pandas, jamais les 7,9 millions de lignes. »

*lignes 141 à 143*

```python
h["centre_bin"] = (h["bin"] + 0.5) * largeur
h["densite"] = h["count"] / h.groupby(groupe)["count"].transform("sum") / largeur
return h.sort_values([groupe, "bin"])
```

**À dire :** « Ici, on calcule le centre de chaque classe et on transforme les comptes en densité, pour comparer des groupes de tailles différentes. »

*lignes 146 à 151*

```python
def rapport_inter_intra(stats: pd.DataFrame) -> float:
    """Dispersion des médianes entre patients / dispersion moyenne au sein d'un patient (IQR).

    Sans unité : comparable entre intensités brutes et z-scores.
    """
    return float(stats["mediane"].std() / (stats["p75"] - stats["p25"]).mean())
```

**À dire :** « Ici, on divise la dispersion des médianes entre patients par la dispersion à l'intérieur d'un patient. On passe de 1,75 en brut à 0,06 après z-score : les écarts entre patients deviennent négligeables. »

*lignes 155 à 157*

```python
def fig_desequilibre(par_patient: pd.DataFrame, glob: pd.DataFrame, chemin) -> None:
    pct_global = 100 * glob.loc[glob.label == 1, "n_blocs"].sum() / glob["n_blocs"].sum()
    d = par_patient.sort_values("pct_lesion")
```

**À dire :** « Cette figure montre la part de lésion par patient ; on calcule d'abord la part globale et on trie les patients. »

*lignes 158 à 161*

```python
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.bar(range(len(d)), d["pct_lesion"], color=BLEU, width=0.7)
ax.axhline(pct_global, color=TEXTE_2, linewidth=1, linestyle="--")
ax.text(0.3, pct_global, f" global : {pct_global:.2f} %", va="bottom", color=TEXTE, fontsize=9)
```

**À dire :** « Ici, une barre par patient, et une ligne pointillée pour la moyenne globale. »

*lignes 162 à 167*

```python
ax.set_yscale("log")
ax.set_xticks(range(len(d)))
ax.set_xticklabels(d["site"], rotation=90, fontsize=7)
ax.set_ylabel("Blocs étiquetés lésion (%)", color=TEXTE)
ax.set_xlabel("Patients triés par proportion de lésion (centre indiqué)", color=TEXTE)
ax.set_title("Déséquilibre des classes : part des blocs de lésion par patient", color=TEXTE, loc="left")
```

**À dire :** « Ici, on met une échelle logarithmique, parce que les parts vont de 0,001 % à 23 %, et on écrit le centre sous chaque barre. »

*lignes 168 à 171*

```python
style_axes(ax)
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on applique le style, on enregistre l'image et on ferme la figure pour libérer la mémoire. »

*lignes 174 à 176*

```python
def fig_taille_lesions(par_patient: pd.DataFrame, chemin) -> None:
    v = par_patient["vol_lesion_ml"]
    bins = np.logspace(np.log10(max(v.min(), 0.01)), np.log10(v.max()), 13)
```

**À dire :** « Cette figure montre la distribution des volumes de lésion, avec des classes régulières en échelle logarithmique. »

*lignes 177 à 182*

```python
fig, ax = plt.subplots(figsize=(7, 4))
comptes, _, _ = ax.hist(v, bins=bins, color=BLEU, edgecolor="white", linewidth=2)
haut = comptes.max() + 1.5   # place au-dessus des barres pour l'annotation
ax.set_ylim(0, haut)
ax.axvline(v.median(), color=TEXTE_2, linestyle="--", linewidth=1)
ax.text(v.median(), haut - 0.2, f"médiane {v.median():.1f} mL ", color=TEXTE, fontsize=9, va="top", ha="right")
```

**À dire :** « Ici, on trace l'histogramme et on marque la médiane, 9,7 mL. »

*lignes 183 à 190*

```python
ax.set_xscale("log")
ax.set_xlabel("Volume de lésion (mL, échelle log)", color=TEXTE)
ax.set_ylabel("Nombre de patients", color=TEXTE)
ax.set_title("Taille des lésions (40 patients)", color=TEXTE, loc="left")
style_axes(ax)
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on passe l'axe en logarithmique, on met les titres et on enregistre. »

*lignes 193 à 199*

```python
def _panneau_quantiles(ax, stats: pd.DataFrame, ordre: list[str]) -> None:
    """Un patient = un point (médiane), un trait épais (P25-P75) et un trait fin (P5-P95)."""
    d = stats.set_index("patient_id").loc[ordre].reset_index()
    x = np.arange(len(d))
    ax.vlines(x, d["p05"], d["p95"], color=BLEU, linewidth=1, alpha=0.6)
    ax.vlines(x, d["p25"], d["p75"], color=BLEU, linewidth=4)
    ax.scatter(x, d["mediane"], s=22, color="white", edgecolor=BLEU, linewidth=1.5, zorder=3)
```

**À dire :** « Cette fonction dessine, pour chaque patient, la médiane, l'intervalle P25-P75 et l'intervalle P5-P95. »

*lignes 200 à 207*

```python
# séparateurs et noms de centres
sites = d["site"].tolist()
debut = 0
for i in range(1, len(sites) + 1):
    if i == len(sites) or sites[i] != sites[debut]:
        if i < len(sites):
            ax.axvline(i - 0.5, color=GRILLE, linewidth=0.8)
        debut = i
```

**À dire :** « Ici, on trace des séparateurs entre les centres. »

*lignes 208 à 212*

```python
centres = d.groupby("site", sort=False).apply(lambda g: g.index.to_numpy().mean(), include_groups=False)
ax.set_xticks(centres.values)
ax.set_xticklabels(centres.index, rotation=90, fontsize=7)
ax.set_xlim(-0.7, len(d) - 0.3)
style_axes(ax)
```

**À dire :** « Ici, on écrit le nom de chaque centre au milieu de ses patients. »

*lignes 215 à 222*

```python
def fig_intensite_patients(brut: pd.DataFrame, z: pd.DataFrame, chemin) -> None:
    ordre = brut.sort_values(["site", "mediane"])["patient_id"].tolist()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    _panneau_quantiles(ax1, brut, ordre)
    ax1.set_yscale("log")
    ax1.set_ylabel("Intensité brute (log)", color=TEXTE)
    ax1.set_title("Intensité par patient, regroupée par centre : brute (haut) et après z-score par patient (bas)",
                  color=TEXTE, loc="left")
```

**À dire :** « Cette figure compare les intensités brutes par patient, en échelle logarithmique en haut, et les z-scores en bas, dans le même ordre. »

*lignes 223 à 229*

```python
_panneau_quantiles(ax2, z, ordre)
ax2.axhline(0, color=TEXTE_2, linewidth=0.8)
ax2.set_ylabel("z-score", color=TEXTE)
ax2.set_xlabel("Centre (point : médiane, trait épais : P25-P75, trait fin : P5-P95)", color=TEXTE)
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, le panneau du bas montre les z-scores centrés sur zéro, puis on enregistre. »

*lignes 232 à 239*

```python
def fig_histo_centres(h_brut: pd.DataFrame, h_z: pd.DataFrame, centres: list[str], chemin) -> None:
    couleurs = dict(zip(centres, [BLEU, ORANGE, AQUA]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    for c in centres:
        b = h_brut[h_brut.site == c]
        ax1.plot(10 ** b["centre_bin"], b["densite"], color=couleurs[c], linewidth=2, label=c)
        zc = h_z[h_z.site == c]
        ax2.plot(zc["centre_bin"], zc["densite"], color=couleurs[c], linewidth=2, label=c)
```

**À dire :** « Cette figure superpose les histogrammes des 3 principaux centres, avant et après normalisation. »

*lignes 240 à 249*

```python
ax1.set_xscale("log")
ax1.set_xlabel("Intensité brute (échelle log)", color=TEXTE)
ax1.set_title("Avant normalisation", color=TEXTE, loc="left")
ax2.set_xlabel("z-score par patient", color=TEXTE)
ax2.set_xlim(-Z_MAX, Z_MAX)
ax2.set_title("Après z-score par patient", color=TEXTE, loc="left")
ax1.set_ylabel("Densité", color=TEXTE)
for ax in (ax1, ax2):
    style_axes(ax)
    ax.legend(frameon=False, title="Centre", labelcolor=TEXTE)
```

**À dire :** « Ici, on règle les axes : intensité en logarithmique à gauche, z-score entre -5 et 5 à droite. »

*lignes 250 à 254*

```python
fig.suptitle(f"Distribution des intensités des blocs de cerveau, {len(centres)} centres les plus représentés",
             color=TEXTE, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on ajoute un titre général et on enregistre. »

*lignes 257 à 261*

```python
def fig_lesion_vs_sain(h: pd.DataFrame, chemin) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, nom, couleur in [(0, "sain", BLEU), (1, "lésion", ORANGE)]:
        d = h[h.label == label]
        ax.plot(d["centre_bin"], d["densite"], color=couleur, linewidth=2, label=nom)
```

**À dire :** « Cette figure compare l'intensité normalisée des blocs sains et des blocs de lésion. »

*lignes 262 à 270*

```python
ax.set_xlim(-Z_MAX, Z_MAX)
ax.set_xlabel("z-score par patient", color=TEXTE)
ax.set_ylabel("Densité", color=TEXTE)
ax.set_title("Intensité normalisée : blocs sains et blocs de lésion", color=TEXTE, loc="left")
style_axes(ax)
ax.legend(frameon=False, labelcolor=TEXTE)
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on règle les axes et on enregistre. On y voit que les lésions sont plus sombres. »

*lignes 274 à 278*

```python
def main() -> None:
    debut = time.perf_counter()
    spark = config.get_spark()
    enregistrer_vues(spark)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, le programme démarre Spark, enregistre les vues et crée le dossier des figures. »

*lignes 280 à 283*

```python
# 1. déséquilibre des classes
glob, par_patient = desequilibre(spark)
n_total = int(glob["n_blocs"].sum())
n_lesion = int(glob.loc[glob.label == 1, "n_blocs"].sum())
```

**À dire :** « Ici, on mesure le déséquilibre des classes : 159 565 blocs de lésion sur 7 931 189. »

*lignes 284 à 287*

```python
log.info("Blocs : %d dont %d lésion (%.2f %%), ratio sain/lésion = %.0f pour 1",
         n_total, n_lesion, 100 * n_lesion / n_total, (n_total - n_lesion) / n_lesion)
log.info("Part de lésion par patient : min %.3f %%, médiane %.2f %%, max %.2f %%",
         par_patient.pct_lesion.min(), par_patient.pct_lesion.median(), par_patient.pct_lesion.max())
```

**À dire :** « Ici, on écrit dans le journal le pourcentage global et les extrêmes par patient. »

*lignes 289 à 291*

```python
# 2. taille des lésions
tailles = classes_taille(spark)
log.info("Lésions par classe de volume :\n%s", tailles.to_string(index=False))
```

**À dire :** « Ici, on calcule les classes de taille. »

*lignes 293 à 297*

```python
# 3. intensités : par patient, par centre, avant et après z-score
brut = intensite_par_patient(spark)
z = zscore_par_patient(spark)
centres = resume_centres(spark)
log.info("Intensité brute par centre (blocs de cerveau) :\n%s", centres.to_string(index=False))
```

**À dire :** « Ici, on calcule les intensités par patient, avant et après z-score, et par centre. »

*lignes 298 à 299*

```python
ratio_medianes = brut["mediane"].max() / brut["mediane"].min()
inter_intra_brut, inter_intra_z = rapport_inter_intra(brut), rapport_inter_intra(z)
```

**À dire :** « Ici, on calcule le rapport entre la plus grande et la plus petite médiane, et le rapport de dispersion avant et après. »

*lignes 300 à 303*

```python
log.info("Médiane d'intensité par patient : de %.1f à %.1f (facteur %.0f)",
         brut["mediane"].min(), brut["mediane"].max(), ratio_medianes)
log.info("Dispersion entre patients / dispersion intra-patient : %.2f brut, %.2f après z-score",
         inter_intra_brut, inter_intra_z)
```

**À dire :** « Ici, on note le résultat : un facteur 58 entre patients, de 43,8 à 2 540. C'est ce qui justifie la normalisation par patient. »

*lignes 305 à 306*

```python
principaux = centres_principaux(spark)
cerveau = spark.table("cerveau").filter(F.col("site").isin(principaux))
```

**À dire :** « Ici, on garde les blocs de cerveau des 3 principaux centres. »

*ligne 307*

```python
h_brut = histogramme(cerveau.withColumn("log_i", F.log10("intensite")), "log_i", LARGEUR_BIN_LOG, "site")
```

**À dire :** « Ici, on fait l'histogramme de l'intensité brute en logarithme. »

*lignes 308 à 310*

```python
zdf = cerveau_zscore(spark).filter(F.abs("z") <= Z_MAX)
h_z = histogramme(zdf.filter(F.col("site").isin(principaux)), "z", LARGEUR_BIN_Z, "site")
h_label = histogramme(zdf, "z", LARGEUR_BIN_Z, "label")
```

**À dire :** « Ici, on fait les histogrammes des z-scores, par centre et par label. »

*lignes 311 à 313*

```python
moy_z = (cerveau_zscore(spark).groupBy("label").agg(F.round(F.avg("z"), 3).alias("z_moyen"))
         .orderBy("label").toPandas())
log.info("z-score moyen par classe :\n%s", moy_z.to_string(index=False))
```

**À dire :** « Ici, on calcule le z-score moyen par label : -0,51 pour la lésion contre +0,01 pour le sain. Les lésions sont plus sombres en T1. »

*lignes 315 à 321*

```python
# 4. figures et tableaux
figs = config.FIGURES_DIR
fig_desequilibre(par_patient, glob, figs / "01_desequilibre_classes.png")
fig_taille_lesions(par_patient, figs / "02_taille_lesions.png")
fig_intensite_patients(brut, z, figs / "03_intensite_par_patient.png")
fig_histo_centres(h_brut, h_z, principaux, figs / "04_histogrammes_centres.png")
fig_lesion_vs_sain(h_label, figs / "05_intensite_lesion_vs_sain.png")
```

**À dire :** « Ici, on écrit les 5 figures. »

*lignes 323 à 325*

```python
par_patient.merge(brut[["patient_id", "p05", "p25", "mediane", "p75", "p95"]], on="patient_id") \
    .to_csv(config.REPORTS_DIR / "exploration_patients.csv", index=False)
centres.to_csv(config.REPORTS_DIR / "exploration_centres.csv", index=False)
```

**À dire :** « Ici, on écrit les tableaux par patient et par centre en CSV. »

*lignes 326 à 339*

```python
resume = {
    "n_blocs": n_total, "n_blocs_lesion": n_lesion,
    "pct_lesion": round(100 * n_lesion / n_total, 3),
    "ratio_sain_lesion": round((n_total - n_lesion) / n_lesion, 1),
    "vol_lesion_ml_median": round(float(par_patient.vol_lesion_ml.median()), 2),
    "classes_taille": tailles.to_dict(orient="records"),
    "mediane_intensite_min": round(float(brut["mediane"].min()), 1),
    "mediane_intensite_max": round(float(brut["mediane"].max()), 1),
    "facteur_medianes": round(float(ratio_medianes), 1),
    "inter_intra_brut": round(inter_intra_brut, 3),
    "inter_intra_zscore": round(inter_intra_z, 3),
    "z_moyen_par_label": moy_z.to_dict(orient="records"),
    "centres_histogrammes": principaux,
}
```

**À dire :** « Ici, on rassemble les chiffres clés dans un résumé. »

*lignes 340 à 342*

```python
(config.REPORTS_DIR / "exploration_resume.json").write_text(
    json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
log.info("5 figures dans %s, tableaux dans %s (%.1f s)", figs, config.REPORTS_DIR, time.perf_counter() - debut)
```

**À dire :** « Ici, on écrit ce résumé en JSON et on note la durée totale : environ 40 secondes. »

*ligne 343*

```python
config.stop_spark()
```

**À dire :** « Ici, on arrête Spark. »

*lignes 346 à 347*

```python
if __name__ == "__main__":
    config.lancer(main)
```

**À dire :** « Ici, on lance le script par config.lancer. »

**À dire (fin du fichier) :** « L'exploration montre deux choses qui guident la suite : 2 % de lésion seulement, et un facteur 58 sur l'intensité entre patients. »


## `src/outils.py`

**À dire (introduction) :** « Ce petit fichier sert à écrire des tableaux markdown pour les rapports. »

*lignes 1 à 9*

```python
"""Petites fonctions communes aux rapports."""
from __future__ import annotations

import numpy as np
import pandas as pd


def vers_markdown(df: pd.DataFrame, decimales: int = 3) -> str:
    """Tableau markdown simple (sans dépendance supplémentaire)."""
```

**À dire :** « Ici, on regroupe les petites fonctions des rapports. Cette fonction transforme un tableau pandas en tableau markdown, sans bibliothèque en plus. »

*lignes 10 à 12*

```python
def cellule(v):
    if v is None:
        return ""
```

**À dire :** « Ici, une valeur vide devient une cellule vide. »

*lignes 13 à 14*

```python
if isinstance(v, (bool, np.bool_)):
    return "oui" if v else "non"
```

**À dire :** « Ici, vrai et faux deviennent oui et non. »

*lignes 15 à 18*

```python
if isinstance(v, (float, np.floating)):
    if not np.isfinite(v):
        return "" if np.isnan(v) else str(v)
    return f"{int(v)}" if float(v).is_integer() else f"{v:.{decimales}f}".rstrip("0").rstrip(".")
```

**À dire :** « Ici, on arrondit les nombres à virgule, et on écrit sans décimale un nombre entier. »

*ligne 19*

```python
return str(v).replace("|", "\\|")
```

**À dire :** « Ici, on protège le caractère barre verticale, qui sépare les colonnes en markdown. »

*lignes 20 à 23*

```python
entete = "| " + " | ".join(map(str, df.columns)) + " |"
separation = "|" + "|".join("---" for _ in df.columns) + "|"
lignes = ["| " + " | ".join(cellule(v) for v in ligne) + " |" for ligne in df.itertuples(index=False)]
return "\n".join([entete, separation, *lignes])
```

**À dire :** « Ici, on écrit l'en-tête, la ligne de séparation, puis une ligne par ligne du tableau. »

**À dire (fin du fichier) :** « Ce fichier est utilisé par les rapports de Spark avancé, du monitoring et de l'optimisation. »


## `pytest.ini`

**À dire (introduction) :** « Ce fichier sert à régler pytest. »

*lignes 1 à 4*

```ini
[pytest]
testpaths = tests
pythonpath = .
addopts = -q -p no:cacheprovider
```

**À dire :** « Ici, on dit où sont les tests, on ajoute le dossier du projet au chemin Python pour pouvoir importer src, et on garde un affichage court. »

*lignes 5 à 6*

```ini
markers =
    spark: test qui démarre une session Spark (lent, demande de la RAM)
```

**À dire :** « Ici, on déclare le marqueur spark pour les tests lents qui démarrent Spark. On peut les éviter avec pytest -m "not spark". »


## `requirements.txt`

**À dire (introduction) :** « Ce fichier sert à fixer les versions des bibliothèques. »

*ligne 1*

```text
# Python 3.12 et Java 17 (JDK) requis
```

**À dire :** « Ici, on rappelle qu'il faut Python 3.12 et Java 17. »

*lignes 2 à 4*

```text
pyspark==4.2.0
nibabel==5.4.2
numpy==2.0.1
```

**À dire :** « Ici, on fixe PySpark 4.2, nibabel pour lire le NIfTI, et numpy. »

*ligne 5*

```text
pandas==2.3.3        # PySpark 4.2 ne supporte pas encore pandas 3
```

**À dire :** « Ici, on reste sur pandas 2.3, parce que PySpark 4.2 ne gère pas encore pandas 3. »

*lignes 6 à 8*

```text
pyarrow==26.0.0
matplotlib==3.11.2
psutil==7.2.2        # contrôle de la RAM disponible au démarrage
```

**À dire :** « Ici, pyarrow sert aux échanges entre Spark et pandas, matplotlib aux figures, psutil à mesurer la RAM. »

*lignes 9 à 11*

```text
pytest==9.2.0
ipykernel==7.4.0
nbconvert==7.18.0
```

**À dire :** « Ici, on a pytest pour les tests, et ipykernel et nbconvert pour exécuter le notebook. »


## `tests/conftest.py`

**À dire (introduction) :** « Ce fichier sert à préparer les tests : un marqueur pour les tests Spark, une session Spark partagée, et un code de sortie spécial si la surveillance a tout arrêté. »

*lignes 4 à 8*

```python
def pytest_collection_modifyitems(items):
    """Marque « spark » les tests qui démarrent la session (pytest -m "not spark" pour les éviter)."""
    for item in items:
        if "spark" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.spark)
```

**À dire :** « Ici, tout test qui utilise la session Spark reçoit automatiquement le marqueur spark. »

*lignes 11 à 16*

```python
def pytest_sessionfinish(session, exitstatus):
    """Si la surveillance a arrêté Spark pendant les tests, code de sortie 2 (comme les scripts)."""
    from src import config
    if config._alerte_surveillance is not None:
        print(f"\nTests interrompus par la surveillance des ressources : {config._alerte_surveillance}")
        session.exitstatus = 2
```

**À dire :** « Ici, si la surveillance a arrêté Spark pendant les tests, pytest sort avec le code 2, comme les scripts. run_all.py peut alors relancer les tests. »

*lignes 19 à 22*

```python
@pytest.fixture(scope="session")
def spark():
    from src import config
    session = config.get_spark()
```

**À dire :** « Ici, on crée une seule session Spark pour tous les tests, avec la même fonction que les scripts. »

*lignes 23 à 24*

```python
# petites tables de test : peu de partitions de shuffle, sinon chaque jointure lance 16 tâches
session.conf.set("spark.sql.shuffle.partitions", "2")
```

**À dire :** « Ici, on met 2 partitions de shuffle, parce que les tables de test sont minuscules. »

*lignes 25 à 26*

```python
yield session
config.stop_spark()
```

**À dire :** « Ici, on donne la session aux tests, puis on l'arrête à la fin. »


## `tests/test_config.py`

**À dire (introduction) :** « Ce fichier sert à tester les garde-fous de ressources, sans démarrer Spark. »

*lignes 1 à 9*

```python
"""Tests des garde-fous de ressources (sans Spark)."""
import pytest

from src import config


def test_verification_arrete_le_script_sous_les_seuils():
    with pytest.raises(config.RessourcesInsuffisantes, match="espace libre"):
        config.verifier_ressources(min_disque_go=1e9, min_ram_go=0)
```

**À dire :** « Ici, avec un seuil de disque impossible à atteindre, on vérifie que le script s'arrête avec le bon message. »

*lignes 10 à 11*

```python
with pytest.raises(config.RessourcesInsuffisantes, match="RAM disponible"):
    config.verifier_ressources(min_disque_go=0, min_ram_go=1e9)
```

**À dire :** « Ici, même chose avec la RAM. »

*ligne 12*

```python
config.verifier_ressources(min_disque_go=0, min_ram_go=0)   # seuils nuls : pas d'arrêt
```

**À dire :** « Ici, avec des seuils nuls, rien ne doit s'arrêter. »

*lignes 15 à 17*

```python
def test_surveillance_declenche_l_action_et_garde_les_minimums():
    mesures = iter([(20.0, 3.0), (12.0, 2.5), (6.0, 2.0)])
    alertes = []
```

**À dire :** « Ici, on prépare trois mesures simulées : 20, 12, puis 6 Go de disque, et une liste qui recevra les alertes. »

*lignes 18 à 19*

```python
s = config.Surveillance(periode_s=0.01, min_disque_go=8, min_ram_go=1,
                        action=alertes.append, mesure=lambda: next(mesures))
```

**À dire :** « Ici, on crée une surveillance avec une fausse mesure et une fausse action. »

*lignes 20 à 21*

```python
assert s.controler() and s.controler()
assert not s.controler()                       # 6 Go < 8 Go
```

**À dire :** « Ici, les deux premières mesures passent, la troisième déclenche l'alerte parce que 6 Go est sous 8 Go. »

*lignes 22 à 23*

```python
assert "disque 6.0 Go" in alertes[0]
assert (s.disque_min, s.ram_min) == (6.0, 2.0)
```

**À dire :** « Ici, on vérifie le message et les minimums retenus. »

*lignes 26 à 30*

```python
class _SessionFactice:
    """Imite la session Spark : enregistre les appels de l'arrêt d'urgence."""
    def __init__(self):
        self.appels = []
        self.sparkContext = self
```

**À dire :** « Ici, on fabrique une fausse session Spark qui note les appels qu'on lui fait. »

*lignes 32 à 36*

```python
def cancelAllJobs(self):
    self.appels.append("cancelAllJobs")

def stop(self):
    self.appels.append("stop")
```

**À dire :** « Ici, elle note l'annulation des jobs et l'arrêt. »

*lignes 39 à 42*

```python
def test_arret_urgence_annule_puis_arrete(monkeypatch):
    session = _SessionFactice()
    monkeypatch.setattr(config, "_spark", session)
    monkeypatch.setattr(config, "_alerte_surveillance", None)
```

**À dire :** « Ici, on installe la fausse session à la place de la vraie. »

*lignes 43 à 45*

```python
config._arret_urgence("RAM trop basse")
assert session.appels == ["cancelAllJobs", "stop"]
assert config._alerte_surveillance == "RAM trop basse"
```

**À dire :** « Ici, on vérifie que l'arrêt d'urgence annule les jobs puis arrête la session, dans cet ordre, et garde le message. »

*lignes 48 à 50*

```python
def test_lancer_sort_proprement_apres_alerte(monkeypatch):
    monkeypatch.setattr(config, "_spark", None)
    monkeypatch.setattr(config, "_alerte_surveillance", "disque 5.0 Go < 8 Go")
```

**À dire :** « Ici, on simule une alerte de la surveillance déjà levée. »

*lignes 52 à 56*

```python
def main_qui_echoue():
    raise RuntimeError("job annulé")
with pytest.raises(SystemExit) as fin:
    config.lancer(main_qui_echoue)
assert fin.value.code == 2
```

**À dire :** « Ici, quand le programme échoue après une alerte, lancer doit sortir avec le code 2. »

*lignes 59 à 62*

```python
def test_lancer_laisse_passer_les_vraies_erreurs(monkeypatch):
    monkeypatch.setattr(config, "_alerte_surveillance", None)
    with pytest.raises(ZeroDivisionError):
        config.lancer(lambda: 1 / 0)
```

**À dire :** « Ici, sans alerte, une vraie erreur comme une division par zéro doit remonter telle quelle. »

*lignes 65 à 68*

```python
def test_surveillance_en_fil_de_fond():
    alertes = []
    s = config.Surveillance(periode_s=0.01, min_disque_go=8, min_ram_go=1,
                            action=alertes.append, mesure=lambda: (5.0, 4.0)).demarrer()
```

**À dire :** « Ici, on démarre une vraie surveillance en fil de fond, avec une mesure toujours trop basse. »

*lignes 69 à 71*

```python
s._fil.join(timeout=2)                         # le fil s'arrête de lui-même après l'alerte
s.arreter()
assert len(alertes) == 1 and "disque" in alertes[0]
```

**À dire :** « Ici, on vérifie que le fil s'arrête tout seul après une seule alerte. »


## `tests/test_donnees.py`

**À dire (introduction) :** « Ce fichier sert à tester le choix des patients sur une petite arborescence ATLAS fabriquée pour le test. »

*lignes 1 à 12*

```python
"""Tests de la sélection des patients sur une petite arborescence ATLAS factice."""
import numpy as np
import nibabel as nib
import pytest

from src import config, donnees


def _creer_sujet(racine, site, sujet, forme=(4, 5, 6), masque=True, forme_masque=None):
    anat = racine / site / sujet / "ses-1" / "anat"
    anat.mkdir(parents=True)
    prefixe = f"{sujet}_ses-1"
```

**À dire :** « Cette fonction crée un faux sujet, avec le même rangement de dossiers qu'ATLAS. »

*ligne 13*

```python
nib.save(nib.Nifti1Image(np.ones(forme, np.int16), np.eye(4)), anat / (prefixe + config.SUFFIXE_T1))
```

**À dire :** « Ici, on écrit une fausse IRM. »

*lignes 14 à 16*

```python
if masque:
    m = np.zeros(forme_masque or forme, np.uint8)
    nib.save(nib.Nifti1Image(m, np.eye(4)), anat / (prefixe + config.SUFFIXE_MASQUE))
```

**À dire :** « Ici, on écrit le masque si on le demande, éventuellement avec une autre taille. »

*lignes 17 à 19*

```python
(anat / (prefixe + config.SUFFIXE_META)).write_text(
    f"SESSION_ID,ATLAS2_DATASET,DAYS_POST_STROKE,CHRONICITY,SITE\n{prefixe},Training,120.0,,{site}\n",
    encoding="utf-8")
```

**À dire :** « Ici, on écrit un CSV de métadonnées avec 120 jours depuis l'AVC. »

*lignes 22 à 25*

```python
@pytest.fixture
def atlas(tmp_path):
    for i in range(6):
        _creer_sujet(tmp_path, f"R00{i % 3}", f"sub-r00{i % 3}s00{i}")
```

**À dire :** « Ici, on crée 6 sujets normaux répartis dans 3 centres. »

*lignes 26 à 28*

```python
_creer_sujet(tmp_path, "R009", "sub-r009s001", masque=False)                 # sans masque
_creer_sujet(tmp_path, "R009", "sub-r009s002", forme_masque=(4, 5, 7))      # dimensions incohérentes
return tmp_path
```

**À dire :** « Ici, on ajoute un sujet sans masque et un sujet dont le masque n'a pas la bonne taille. »

*lignes 31 à 35*

```python
def test_decouverte_ignore_sujets_sans_masque(atlas):
    patients = donnees.decouvrir_patients(atlas)
    ids = {p.patient_id for p in patients}
    assert len(patients) == 7
    assert "sub-r009s001" not in ids
```

**À dire :** « Ici, on vérifie qu'on trouve 7 sujets et que celui sans masque est ignoré. »

*lignes 36 à 38*

```python
p = next(p for p in patients if p.patient_id == "sub-r000s000")
assert p.site == "R000" and p.jours_post_avc == 120.0
assert p.t1_rel.startswith("R000/sub-r000s000/")
```

**À dire :** « Ici, on vérifie le centre, les jours depuis l'AVC et le chemin relatif. »

*lignes 41 à 46*

```python
def test_selection_reproductible_et_independante_de_l_ordre(atlas):
    patients = donnees.decouvrir_patients(atlas)
    a = donnees.selectionner(patients, 3, seed=42)
    b = donnees.selectionner(list(reversed(patients)), 3, seed=42)
    assert [p.patient_id for p in a] == [p.patient_id for p in b]
    assert len({p.patient_id for p in a}) == 3
```

**À dire :** « Ici, avec la même graine, la liste à l'endroit et la liste inversée doivent donner les mêmes patients. »

*lignes 49 à 51*

```python
def test_selection_trop_grande(atlas):
    with pytest.raises(ValueError):
        donnees.selectionner(donnees.decouvrir_patients(atlas), 50, seed=1)
```

**À dire :** « Ici, demander 50 patients sur 7 doit donner une erreur. »

*lignes 54 à 58*

```python
def test_verification_exclut_dimensions_incoherentes(atlas, tmp_path):
    patients = donnees.decouvrir_patients(atlas)
    valides = donnees.verifier_entetes(patients, atlas)
    assert "sub-r009s002" not in {p.patient_id for p in valides}
    assert (valides[0].dim_x, valides[0].dim_y, valides[0].dim_z) == (4, 5, 6)
```

**À dire :** « Ici, le sujet aux dimensions incohérentes doit être exclu, et les dimensions des autres retenues. »

*lignes 61 à 65*

```python
def test_manifeste_aller_retour(atlas, tmp_path):
    sortie = tmp_path / "out" / "manifeste.csv"
    choisis = donnees.preparer_sous_ensemble(n=4, seed=7, atlas_dir=atlas, sortie=sortie)
    lignes = donnees.lire_manifeste(sortie)
    assert [l["patient_id"] for l in lignes] == [p.patient_id for p in choisis]
```

**À dire :** « Ici, on écrit un manifeste et on le relit : on doit retrouver les mêmes patients. »


## `tests/test_ingestion.py`

**À dire (introduction) :** « Ce fichier sert à tester l'agrégation par blocs, sur des petits volumes fabriqués à la main, puis l'ingestion Spark complète. »

*lignes 1 à 10*

```python
"""Tests de l'agrégation par blocs et de l'ingestion Spark."""
import nibabel as nib
import numpy as np
import pytest

from src import ingestion


def _lecteur(t1, masque):
    return lambda z0, z1: (t1[:, :, z0:z1], masque[:, :, z0:z1])
```

**À dire :** « Ici, on fabrique un lecteur de tranches à partir de tableaux numpy, à la place d'un vrai fichier. »

*lignes 13 à 16*

```python
def test_taille_bloc():
    assert ingestion.taille_bloc((1.0, 1.0, 1.0), 2.0) == (2, 2, 2)
    assert ingestion.taille_bloc((0.5, 0.47, 0.47), 2.0) == (4, 4, 4)
    assert ingestion.taille_bloc((0.94, 3.0, 0.94), 2.0) == (2, 1, 2)
```

**À dire :** « Ici, on vérifie la taille des blocs : 2 pour 1 mm, 4 pour 0,5 mm, et 1 sur un axe à 3 mm. »

*lignes 19 à 21*

```python
def test_moyenne_et_label_par_bloc():
    t1 = np.zeros((4, 4, 4), np.float32)
    t1[:2, :2, :2] = np.arange(8).reshape(2, 2, 2)   # bloc (0,0,0) : 7 voxels non nuls sur 8
```

**À dire :** « Ici, on crée un volume où le premier bloc a 7 voxels non nuls sur 8. »

*lignes 22 à 23*

```python
masque = np.zeros_like(t1, np.uint8)
masque[:2, :2, 0] = 1                              # 4 voxels sur 8 -> frac 0.5
```

**À dire :** « Ici, la moitié du bloc est de la lésion. »

*lignes 24 à 25*

```python
df = ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.5, 0.5)
b = df[(df.x == 0) & (df.y == 0) & (df.z == 0)].iloc[0]
```

**À dire :** « Ici, on agrège et on prend le premier bloc. »

*lignes 26 à 30*

```python
assert b.intensite == pytest.approx(3.5)
assert b.frac_cerveau == pytest.approx(7 / 8)
assert b.frac_lesion == pytest.approx(0.5)
assert b.label == 1
assert len(df) == 1   # les autres blocs sont vides
```

**À dire :** « Ici, on vérifie la moyenne 3,5, la part de cerveau 7/8, la part de lésion 0,5 et le label 1, et que les blocs vides sont retirés. »

*lignes 33 à 37*

```python
def test_conservation_de_la_lesion_et_bloc_lesion_hors_cerveau_garde():
    rng = np.random.default_rng(0)
    t1 = rng.uniform(1, 100, (9, 7, 5)).astype(np.float32)   # dimensions non multiples du bloc
    t1[:3] = 0                                                # zone hors cerveau
    masque = (rng.uniform(size=t1.shape) > 0.8).astype(np.uint8)
```

**À dire :** « Ici, on crée un volume aléatoire, aux dimensions pas multiples du bloc, avec une zone hors cerveau et de la lésion partout. »

*lignes 38 à 40*

```python
df = ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.5, 0.5)
# somme des proportions x 8 voxels par bloc = nombre de voxels de lésion d'origine
assert round(df.frac_lesion.sum() * 8) == masque.sum()
```

**À dire :** « Ici, la somme des parts de lésion fois 8 doit redonner exactement le nombre de voxels de lésion : rien n'est perdu. »

*ligne 41*

```python
assert (df[df.frac_cerveau < 0.5].frac_lesion > 0).all()
```

**À dire :** « Ici, un bloc hors cerveau gardé doit forcément contenir de la lésion. »

*lignes 44 à 47*

```python
def test_seuil_lesion():
    t1 = np.ones((2, 2, 2), np.float32)
    masque = np.zeros((2, 2, 2), np.uint8)
    masque[0, 0, 0] = 1   # 1/8 de lésion
```

**À dire :** « Ici, un bloc avec un seul voxel de lésion sur 8. »

*lignes 48 à 49*

```python
assert ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.5, 0.5).label.sum() == 0
assert ingestion.agreger_volume(_lecteur(t1, masque), t1.shape, (2, 2, 2), 0.1, 0.5).label.sum() == 1
```

**À dire :** « Ici, au seuil 0,5 il n'est pas lésion, au seuil 0,1 il l'est. »

*lignes 52 à 55*

```python
def test_manifeste_reparti_en_alternance(spark, tmp_path):
    patients = [{"patient_id": f"p{i}", "t1_rel": "a", "masque_rel": "b"} for i in range(10)]
    df = ingestion.manifeste_spark(spark, patients, tmp_path, parallelisme=4)
    assert df.rdd.getNumPartitions() == 4
```

**À dire :** « Ici, avec 10 patients et 4 partitions, on vérifie qu'on a bien 4 partitions. »

*lignes 56 à 57*

```python
parts = df.rdd.glom().map(lambda ls: [r.patient_id for r in ls]).collect()
assert parts == [["p0", "p4", "p8"], ["p1", "p5", "p9"], ["p2", "p6"], ["p3", "p7"]]
```

**À dire :** « Ici, on vérifie la répartition en alternance : p0, p4, p8 dans la première partition, et ainsi de suite. »

*lignes 60 à 65*

```python
def test_ingestion_spark_bout_en_bout(spark, tmp_path):
    atlas = tmp_path / "atlas"
    patients = []
    rng = np.random.default_rng(1)
    # sub-2 : petite lésion à cheval sur 8 blocs de 4x4x4, aucun n'atteint le seuil de 0.5
    cas = [(1.0, slice(2, 6)), (0.5, slice(4, 12)), (0.5, slice(2, 6))]
```

**À dire :** « Ici, on prépare trois faux patients : des voxels de 1 mm, des voxels de 0,5 mm, et une petite lésion faite exprès pour disparaître au seuil. »

*lignes 66 à 76*

```python
for i, (zoom, zone) in enumerate(cas):
    dossier = atlas / f"P{i}"
    dossier.mkdir(parents=True)
    forme = (8, 8, 8) if zoom == 1.0 else (16, 16, 16)
    t1 = rng.uniform(1, 50, forme).astype(np.float32)
    masque = np.zeros(forme, np.uint8)
    masque[zone, zone, zone] = 1
    aff = np.diag([zoom, zoom, zoom, 1.0])
    nib.save(nib.Nifti1Image(t1, aff), dossier / "t1.nii.gz")
    nib.save(nib.Nifti1Image(masque, aff), dossier / "m.nii.gz")
    patients.append({"patient_id": f"sub-{i}", "t1_rel": f"P{i}/t1.nii.gz", "masque_rel": f"P{i}/m.nii.gz"})
```

**À dire :** « Ici, on écrit les fausses IRM et les masques au format NIfTI, et on construit le manifeste. »

*lignes 78 à 80*

```python
sortie = tmp_path / "voxels"
ingestion.ingerer(spark, patients, atlas, sortie)
assert {p.name for p in sortie.iterdir() if p.is_dir()} == {f"patient_id=sub-{i}" for i in range(3)}
```

**À dire :** « Ici, on lance la vraie ingestion Spark et on vérifie qu'il y a un dossier par patient. »

*lignes 81 à 83*

```python
df = spark.read.parquet(str(sortie))
assert df.filter("patient_id = 'sub-0'").count() == 64        # grille 4x4x4 (bloc 2)
assert df.filter("patient_id = 'sub-1'").count() == 64        # grille 4x4x4 (bloc 4)
```

**À dire :** « Ici, on vérifie le nombre de blocs : 64 pour chacun des deux premiers patients. »

*lignes 85 à 86*

```python
controle = ingestion.controler_lesions(spark, patients, atlas, sortie).set_index("patient_id")
assert (controle.lesion_reconstituee == controle.n_lesion_natif).all()
```

**À dire :** « Ici, on lance le contrôle : la lésion reconstituée doit égaler la lésion d'origine. »

*lignes 87 à 89*

```python
assert list(controle.statut) == ["ok", "ok", "DISPARUE au seuil"]
assert controle.loc["sub-1", "bloc_x"] == 4
assert controle.loc["sub-1", "n_blocs_label1"] == 8
```

**À dire :** « Ici, on vérifie que le troisième patient est bien détecté « disparu au seuil », et la taille des blocs à 0,5 mm. »


## `tests/test_exploration.py`

**À dire (introduction) :** « Ce fichier sert à tester les fonctions d'exploration. »

*lignes 1 à 13*

```python
"""Tests des fonctions d'exploration (histogramme Spark, z-score, indicateur inter/intra)."""
import pandas as pd
import pytest
from pyspark.sql import functions as F

from src import exploration


def test_histogramme_densite_normalisee(spark):
    df = spark.createDataFrame([("A", 0.05), ("A", 0.15), ("A", 0.16), ("B", 0.5)], "site string, v double")
    h = exploration.histogramme(df, "v", 0.1, "site")
    a = h[h.site == "A"].set_index("bin")
    assert a.loc[0, "count"] == 1 and a.loc[1, "count"] == 2
```

**À dire :** « Ici, on vérifie que l'histogramme Spark compte correctement les valeurs dans chaque classe. »

*lignes 14 à 16*

```python
# l'aire sous chaque histogramme vaut 1
for _, g in h.groupby("site"):
    assert (g["densite"] * 0.1).sum() == pytest.approx(1.0)
```

**À dire :** « Ici, on vérifie que l'aire sous chaque histogramme vaut 1. »

*lignes 19 à 23*

```python
def test_zscore_par_patient(spark):
    lignes = [("p1", "A", float(i), 0.9, 0) for i in (10, 20, 30)] + \
             [("p2", "B", float(i), 0.9, 0) for i in (1000, 2000, 3000)]
    df = spark.createDataFrame(lignes, "patient_id string, site string, intensite double, frac_cerveau double, label int")
    df.createOrReplaceTempView("cerveau")
```

**À dire :** « Ici, on crée deux patients dont l'intensité diffère d'un facteur 100. »

*lignes 24 à 26*

```python
z = exploration.cerveau_zscore(spark).orderBy("patient_id", "intensite").select("z").toPandas()["z"]
# même z-score pour deux patients dont l'échelle diffère d'un facteur 100
assert list(z[:3].round(6)) == list(z[3:].round(6)) == [-1.0, 0.0, 1.0]
```

**À dire :** « Ici, après z-score, les deux patients doivent avoir exactement les mêmes valeurs : -1, 0 et 1. »

*lignes 29 à 33*

```python
def test_rapport_inter_intra():
    homogene = pd.DataFrame({"mediane": [0.0, 0.0], "p25": [-1, -1], "p75": [1, 1]})
    heterogene = pd.DataFrame({"mediane": [0.0, 10.0], "p25": [-1, 9], "p75": [1, 11]})
    assert exploration.rapport_inter_intra(homogene) == 0
    assert exploration.rapport_inter_intra(heterogene) > 3
```

**À dire :** « Ici, des patients identiques donnent un rapport nul, des patients décalés un rapport supérieur à 3. »


---

**À dire (transition) :** « Ma partie s'arrête sur une table propre et sur un constat : les intensités ne sont pas comparables d'un patient à l'autre, et la lésion ne fait que 2 % des blocs. Yosra va vous montrer comment on corrige ça avec les features et comment on entraîne les modèles. »

