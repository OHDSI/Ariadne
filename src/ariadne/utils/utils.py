# Copyright 2025 Observational Health Data Sciences and Informatics
#
# This file is part of Ariadne
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import os


def get_project_root() -> Path:
    """Returns the path to the project root directory.

    Assumes this file is at src/ariadne/utils/config.py,
    so the root is 3 levels up.
    """

    return Path(__file__).resolve().parent.parent.parent.parent


def get_environment_variable(name: str) -> str:
    """Retrieves the value of the specified environment variable.

    Args:
        name: The name of the environment variable.

    Returns:
        The value of the environment variable.
    Raises:
        EnvironmentError: If the environment variable is not set.
    """

    value = os.getenv(name)
    if value is None:
        raise EnvironmentError(f"Environment variable '{name}' is not set.")
    return value


def get_vocab_connection_string(db_config_file: [str | Path] = "config.yml") -> str:
    """Returns the SQLAlchemy connection string for the vocabulary database.

    If the database configuration YAML file exists (relative paths are resolved against the project root), the
    connection string is built from its driver, user, password, host, port, and dbname fields. Otherwise, the
    VOCAB_CONNECTION_STRING environment variable is used.

    Args:
        db_config_file: Path to the database configuration YAML file.

    Returns:
        The connection string, e.g. 'postgresql+psycopg://user:password@host:5432/dbname'.
    Raises:
        EnvironmentError: If the file does not exist and the environment variable is not set.
    """

    path = Path(resolve_path(db_config_file))
    if not path.exists():
        return get_environment_variable("VOCAB_CONNECTION_STRING")

    import yaml
    from sqlalchemy.engine import URL

    with path.open("r", encoding="utf-8") as fh:
        db_config = yaml.safe_load(fh) or {}
    driver = db_config.get("driver", "postgresql")
    if driver == "postgresql":
        driver = "postgresql+psycopg"
    url = URL.create(
        drivername=driver,
        username=db_config.get("user"),
        password=db_config.get("password"),
        host=db_config.get("host"),
        port=db_config.get("port"),
        database=db_config.get("dbname"),
    )
    return url.render_as_string(hide_password=False)


def resolve_path(path: [str | Path]) -> str:
    """If the path is relative, makes it absolute by prepending the project root.

    Args:
        path: The file path to resolve.
    Returns:
        The absolute file path as a string.
    """
    
    p = Path(path)
    if not p.is_absolute():
        p = get_project_root() / p
    return str(p.resolve())
