"""Compartir filas de observaciones y directorios de las fuentes simuladas."""

from pathlib import Path

import pytest

from recoleccion_datos.infraestructura.observaciones import ConfiguracionFuente
from recoleccion_datos.preparacion.matrices import COLUMNAS_COMPLETA


def fila_homologada(**campos: str) -> dict[str, str]:
    """Preparar las columnas de una observación sin completar sus campos ausentes."""
    return dict.fromkeys(COLUMNAS_COMPLETA, "NaN") | campos


@pytest.fixture
def configuracion_fuente(tmp_path: Path) -> ConfiguracionFuente:
    """Aislar en el directorio de la prueba las entradas y salidas de una fuente."""
    return ConfiguracionFuente(directorio_salida=tmp_path, directorio_cache=tmp_path)
