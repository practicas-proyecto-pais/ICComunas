"""Compartir datos de prueba y controlar las descargas opcionales de integración."""

import csv
from collections.abc import Callable
from io import StringIO
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

from src import ICC, EjecucionICC, HiperparametrosICC
from src._tipos import Variable

# Verificamos las figuras sin depender de una interfaz gráfica ni de Tk
matplotlib.use("Agg")

N_COMUNAS_2016 = 27
N_EXTERNAS_2016 = 20
N_PREGUNTAS_2016 = 44
N_INDICADORES_2016 = N_EXTERNAS_2016 + N_PREGUNTAS_2016
N_NORMALIZADAS_2016 = N_INDICADORES_2016 - 1
N_ENCUESTA_NORMALIZADAS_2016 = N_PREGUNTAS_2016 - 1
N_RESPUESTAS_2016 = 1188
N_RESPUESTAS_VALIDAS_2016 = 1161


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Registrar la opción para incluir las pruebas con descargas reales.

    Parameters
    ----------
    parser : pytest.Parser
        Analizador de opciones de pytest.
    """
    parser.addoption(
        "--descargas-reales",
        action="store_true",
        default=False,
        help="Incluir las pruebas que descargan fuentes públicas de 2024, 2025 y 2026.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """
    Omitir únicamente las descargas marcadas como opcionales si no se solicitaron.

    Parameters
    ----------
    config : pytest.Config
        Configuración de la ejecución de pytest.
    items : list of pytest.Item
        Pruebas recopiladas, incluidas las combinaciones parametrizadas.
    """
    if config.getoption("--descargas-reales"):
        return

    omitir = pytest.mark.skip(reason="Requiere la opción explícita --descargas-reales.")
    for item in items:
        marca = item.get_closest_marker("descargas_reales")
        if marca is not None and marca.kwargs.get("opcional"):
            item.add_marker(omitir)


@pytest.fixture(scope="session")
def directorio_datos_2016() -> Path:
    """
    Localizar las fuentes originales desde cualquier directorio.

    Returns
    -------
    pathlib.Path
        Directorio de datos de prueba dentro del repositorio.
    """
    return Path(__file__).resolve().parents[1] / "data" / "datos_2016"


@pytest.fixture
def crear_icc(directorio_datos_2016: Path) -> Callable[..., ICC]:
    """
    Proporcionar estudios independientes con o sin filtrado inicial.

    Returns
    -------
    callable
        Constructor que lee los archivos de 2016 sin escribir en ellos.
    """

    def crear(
        filtrar_nan: bool | None = None,
        *,
        datos_externos: str | Path | None = None,
        incluir_encuesta: bool = True,
        hiperparametros: HiperparametrosICC | None = None,
        ejecucion: EjecucionICC | None = None,
    ) -> ICC:
        """Crear un análisis con las fuentes de 2016 y el filtrado de ausencias solicitado."""
        return ICC(
            datos_externos=datos_externos
            if datos_externos is not None
            else directorio_datos_2016 / "externos_icc_original.csv",
            datos_encuesta=directorio_datos_2016 / "encuesta_icc_original.csv"
            if incluir_encuesta
            else None,
            preguntas_indices=directorio_datos_2016 / "preguntas_indices.json"
            if incluir_encuesta
            else None,
            datos_comunas=directorio_datos_2016 / "datos_comunas.json",
            filtrar_nan=filtrar_nan,
            hiperparametros=hiperparametros,
            ejecucion=ejecucion,
        )

    return crear


@pytest.fixture
def icc_2016(crear_icc: Callable[[bool], ICC]) -> ICC:
    """
    Cargar un estudio que conserva todas las ausencias originales.

    Returns
    -------
    ICC
        Instancia nueva para cada prueba.
    """
    return crear_icc(False)


@pytest.fixture
def matriz_2016(icc_2016: ICC) -> pd.DataFrame:
    """
    Construir la matriz conjunta sin imputar observaciones.

    Returns
    -------
    pandas.DataFrame
        Valores externos y de encuesta en sus escalas originales.
    """
    return icc_2016.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )


@pytest.fixture
def limites_encuesta(matriz_2016: pd.DataFrame) -> dict[Variable, tuple[float, float]]:
    """
    Fijar la escala de referencia de las preguntas numéricas.

    Returns
    -------
    dict
        Límites [1, 7] por pregunta de la matriz construida.
    """
    return {
        variable: (1.0, 7.0)
        for variable in map(Variable.desde_tupla, matriz_2016.columns)
        if variable.fuente == "Encuesta"
    }


@pytest.fixture
def normalizada_2016(
    icc_2016: ICC, limites_encuesta: dict[Variable, tuple[float, float]]
) -> pd.DataFrame:
    """
    Normalizar respetando el sentido declarado en las fuentes.

    Returns
    -------
    pandas.DataFrame
        Puntajes [0, 100], con la pregunta abierta excluida.
    """
    return icc_2016.matriz.normalizar_matriz(limites=limites_encuesta)


@pytest.fixture
def leer_csv() -> Callable[[Path], list[dict[str, str]]]:
    """
    Leer las salidas sin convertir códigos, ceros ni ausencias textuales.

    Returns
    -------
    callable
        Lector de CSV UTF-8 con o sin BOM.
    """

    def leer(archivo: Path) -> list[dict[str, str]]:
        """Leer un CSV de prueba, admitiendo UTF-8 con o sin BOM."""
        with archivo.open(encoding="utf-8-sig", newline="") as contenido:
            return list(csv.DictReader(contenido))

    return leer


@pytest.fixture
def tabla_sii() -> Callable[[list[str], list[list[str]]], str]:
    """Construir tablas tributarias con encabezados explícitos y separador tabulado."""

    def construir(encabezados: list[str], filas: list[list[str]]) -> str:
        """Serializar los registros de prueba sin descargar publicaciones."""
        salida = StringIO()
        escritor = csv.writer(salida, delimiter="\t")
        escritor.writerow(encabezados)
        escritor.writerows(filas)
        return salida.getvalue()

    return construir
