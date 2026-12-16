"""Tests des garde-fous de ressources (sans Spark)."""
import pytest

from src import config


def test_verification_arrete_le_script_sous_les_seuils():
    with pytest.raises(config.RessourcesInsuffisantes, match="espace libre"):
        config.verifier_ressources(min_disque_go=1e9, min_ram_go=0)
    with pytest.raises(config.RessourcesInsuffisantes, match="RAM disponible"):
        config.verifier_ressources(min_disque_go=0, min_ram_go=1e9)
    config.verifier_ressources(min_disque_go=0, min_ram_go=0)   # seuils nuls : pas d'arrêt


def test_surveillance_declenche_l_action_et_garde_les_minimums():
    mesures = iter([(20.0, 3.0), (12.0, 2.5), (6.0, 2.0)])
    alertes = []
    s = config.Surveillance(periode_s=0.01, min_disque_go=8, min_ram_go=1,
                            action=alertes.append, mesure=lambda: next(mesures))
    assert s.controler() and s.controler()
    assert not s.controler()                       # 6 Go < 8 Go
    assert "disque 6.0 Go" in alertes[0]
    assert (s.disque_min, s.ram_min) == (6.0, 2.0)


class _SessionFactice:
    """Imite la session Spark : enregistre les appels de l'arrêt d'urgence."""
    def __init__(self):
        self.appels = []
        self.sparkContext = self

    def cancelAllJobs(self):
        self.appels.append("cancelAllJobs")

    def stop(self):
        self.appels.append("stop")


def test_arret_urgence_annule_puis_arrete(monkeypatch):
    session = _SessionFactice()
    monkeypatch.setattr(config, "_spark", session)
    monkeypatch.setattr(config, "_alerte_surveillance", None)
    config._arret_urgence("RAM trop basse")
    assert session.appels == ["cancelAllJobs", "stop"]
    assert config._alerte_surveillance == "RAM trop basse"


def test_lancer_sort_proprement_apres_alerte(monkeypatch):
    monkeypatch.setattr(config, "_spark", None)
    monkeypatch.setattr(config, "_alerte_surveillance", "disque 5.0 Go < 8 Go")

    def main_qui_echoue():
        raise RuntimeError("job annulé")
    with pytest.raises(SystemExit) as fin:
        config.lancer(main_qui_echoue)
    assert fin.value.code == 2


def test_lancer_laisse_passer_les_vraies_erreurs(monkeypatch):
    monkeypatch.setattr(config, "_alerte_surveillance", None)
    with pytest.raises(ZeroDivisionError):
        config.lancer(lambda: 1 / 0)


def test_surveillance_en_fil_de_fond():
    alertes = []
    s = config.Surveillance(periode_s=0.01, min_disque_go=8, min_ram_go=1,
                            action=alertes.append, mesure=lambda: (5.0, 4.0)).demarrer()
    s._fil.join(timeout=2)                         # le fil s'arrête de lui-même après l'alerte
    s.arreter()
    assert len(alertes) == 1 and "disque" in alertes[0]
