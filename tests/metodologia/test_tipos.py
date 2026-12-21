"""Identificadores explícitos de variables y conversión con pandas."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, is_dataclass, replace

import numpy as np
import pandas as pd
import pytest

from src import Variable
from src._constantes import NIVELES_VARIABLE


@pytest.mark.parametrize(
    "atributo", ["subsistema", "fuente", "nombre", "sentido", "categoria"]
)
def test_variable_es_inmutable_y_utilizable_como_clave(atributo: str) -> None:
    """Conservar claves estables al copiar y variar configuraciones."""
    variable = Variable("Sociedad", "Externa", "GINI", "negativo", "Movilidad Social")

    with pytest.raises(FrozenInstanceError):
        setattr(variable, atributo, "Otro")


def test_variable_unifica_ausencias_y_conserva_el_multiindice() -> None:
    """Comparar ausencias independientes sin perder el formato de las matrices."""
    primera = Variable.desde_tupla(("Gobernanza", "Encuesta", "15", float("nan"), None))
    segunda = Variable.desde_tupla(("Gobernanza", "Encuesta", "15", None, float("nan")))
    indice = pd.MultiIndex.from_tuples([primera.como_tupla()], names=NIVELES_VARIABLE)
    datos = pd.DataFrame([[np.nan]], columns=indice)

    assert primera == segunda == Variable.desde_tupla(indice[0])
    assert len({primera, segunda}) == 1
    assert primera.sentido is None and primera.categoria is None

    assert datos[segunda.como_tupla()].isna().all()
    assert np.asarray(indice.get_level_values("Sentido").isna()).all()
    assert np.asarray(indice.get_level_values("Categoría").isna()).all()


@pytest.mark.parametrize(
    "identificador",
    [
        None,
        "variable",
        ("s", "f", "v"),
        ("s", "f", 3, None, None),
        ("s", "f", "v", 1, None),
        ("s", "f", "v", None, 2.0),
    ],
)
def test_variable_rechaza_identificadores_invalidos(identificador: object) -> None:
    """Rechazar estructuras que no identifican los cinco atributos de una variable."""
    with pytest.raises(ValueError):
        Variable.desde_tupla(identificador)


def test_variable_conserva_identidad_y_claves_al_copiar() -> None:
    """Mantener los metadatos y las claves estables sin repetir las mutaciones."""
    variable = Variable("Sociedad", "Externa", "GINI", "negativo", "Movilidad Social")
    assert is_dataclass(variable)
    assert variable.nombre == "GINI"
    assert variable.fuente == "Externa"
    assert {variable: 1.0}[deepcopy(variable)] == 1.0
    assert replace(variable, categoria="Otra") != variable
