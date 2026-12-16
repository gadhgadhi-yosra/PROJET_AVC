import pytest


def pytest_collection_modifyitems(items):
    """Marque « spark » les tests qui démarrent la session (pytest -m "not spark" pour les éviter)."""
    for item in items:
        if "spark" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.spark)


def pytest_sessionfinish(session, exitstatus):
    """Si la surveillance a arrêté Spark pendant les tests, code de sortie 2 (comme les scripts)."""
    from src import config
    if config._alerte_surveillance is not None:
        print(f"\nTests interrompus par la surveillance des ressources : {config._alerte_surveillance}")
        session.exitstatus = 2


@pytest.fixture(scope="session")
def spark():
    from src import config
    session = config.get_spark()
    # petites tables de test : peu de partitions de shuffle, sinon chaque jointure lance 16 tâches
    session.conf.set("spark.sql.shuffle.partitions", "2")
    yield session
    config.stop_spark()
