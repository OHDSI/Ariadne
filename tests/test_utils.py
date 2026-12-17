from sqlalchemy.engine import make_url

from ariadne.utils.utils import get_vocab_connection_string


def test_get_vocab_connection_string_builds_url_from_config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VOCAB_CONNECTION_STRING", "postgresql+psycopg://env_user:env_pw@env_host/env_db")
    db_config_file = tmp_path / "config.yml"
    db_config_file.write_text(
        'driver: "postgresql"\n'
        'dbname: "ohdsi"\n'
        'user: "postgres"\n'
        'password: "p@ss:word/1"\n'
        'host: "127.0.0.1"\n'
        "port: 5432\n",
        encoding="utf-8",
    )

    url = make_url(get_vocab_connection_string(db_config_file))

    assert url.drivername == "postgresql+psycopg"
    assert url.username == "postgres"
    assert url.password == "p@ss:word/1"
    assert url.host == "127.0.0.1"
    assert url.port == 5432
    assert url.database == "ohdsi"


def test_get_vocab_connection_string_falls_back_to_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("VOCAB_CONNECTION_STRING", "postgresql+psycopg://env_user:env_pw@env_host/env_db")

    assert get_vocab_connection_string(tmp_path / "missing.yml") == (
        "postgresql+psycopg://env_user:env_pw@env_host/env_db"
    )
