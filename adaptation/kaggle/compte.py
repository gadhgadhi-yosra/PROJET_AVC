"""Identifiant du compte Kaggle : jamais écrit dans le code, lu comme le fait le CLI Kaggle.

Ordre : valeur passée explicitement (--username), variable KAGGLE_USERNAME, puis champ « username » de
kaggle.json dans KAGGLE_CONFIG_DIR (défaut : ~/.kaggle).
"""
import json
import os
from pathlib import Path


def kaggle_username(explicit=None):
    if explicit:
        return explicit
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    config = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle") / "kaggle.json"
    if config.is_file():
        username = json.loads(config.read_text(encoding="utf-8")).get("username")
        if username:
            return username
    raise SystemExit("Compte Kaggle inconnu : passer --username, définir KAGGLE_USERNAME, ou placer kaggle.json "
                     f"(kaggle.com > Settings > API > Create New Token) dans {config.parent}")
