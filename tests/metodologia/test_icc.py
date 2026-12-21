"""Carga real de 2016 y coordinación de las etapas desde ICC."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import pytest

from src import ICC, ConfiguracionIndices, EjecucionICC, HiperparametrosICC
from src._io import leer_metadatos
from src._tipos import Variable
from src.clustering import Clustering
from src.indices import Indices
from src.matriz_datos import MatrizDatos
from src.pca import PCA
from src.reduccion import Reduccion
from src.robustez import AnalisisRobustez
from tests.conftest import (
    N_COMUNAS_2016,
    N_EXTERNAS_2016,
    N_RESPUESTAS_2016,
    N_RESPUESTAS_VALIDAS_2016,
)

# isort: split

# isort: split


def test_api_centralizada(icc_2016: ICC) -> None:
    """Exponer todas las etapas vinculadas al mismo estudio."""
    etapas = (
        (icc_2016.matriz, MatrizDatos),
        (icc_2016.reduccion, Reduccion),
        (icc_2016.pca, PCA),
        (icc_2016.clustering, Clustering),
        (icc_2016.indices, Indices),
        (icc_2016.robustez, AnalisisRobustez),
    )

    for etapa, clase in etapas:
        assert isinstance(etapa, clase)
        assert etapa.padre is icc_2016


def test_territorios_no_se_expanden_desde_json(
    icc_2016: ICC, directorio_datos_2016: Path
) -> None:
    """Conservar las 27 unidades observadas y sus agrupaciones territoriales."""
    unidades = set(icc_2016.datos_externos["Unidad Territorial"])
    registro = leer_metadatos(directorio_datos_2016 / "datos_comunas.json")

    assert len(unidades) == N_COMUNAS_2016
    assert set(icc_2016.datos_comunas) == unidades
    assert "Coquimbo-La Serena" in unidades
    assert registro.keys() - unidades

    for unidad in unidades - registro.keys():
        assert all(valor is None for valor in icc_2016.datos_comunas[unidad].values())


def test_filtrado_de_nan_se_aplica_solo_en_memoria(
    crear_icc: Callable[[bool], ICC], directorio_datos_2016: Path
) -> None:
    """Retirar filas vacías sin alterar los CSV ni los metadatos opcionales."""
    ruta = directorio_datos_2016 / "encuesta_icc_original.csv"
    contenido = ruta.read_bytes()

    sin_filtrar, filtrado = crear_icc(False), crear_icc(True)

    assert len(sin_filtrar.datos_encuesta) == N_RESPUESTAS_2016
    assert len(filtrado.datos_encuesta) == N_RESPUESTAS_VALIDAS_2016
    assert "15" in set(sin_filtrar.datos_encuesta["Pregunta"])
    assert "15" not in set(filtrado.datos_encuesta["Pregunta"])

    pd.testing.assert_frame_equal(
        filtrado.datos_encuesta,
        sin_filtrar.datos_encuesta.dropna(
            subset=["Unidad Territorial", "Pregunta", "Valor"]
        ).reset_index(drop=True),
    )

    assert ruta.read_bytes() == contenido


@pytest.mark.parametrize("filtrar_nan", [False, True])
def test_filtrar_no_descarta_sentidos_ausentes(
    directorio_datos_2016: Path,
    tmp_path: Path,
    filtrar_nan: bool,
    crear_icc: Callable[..., ICC],
) -> None:
    """Los metadatos de sentido se validan sin ocultar sus observaciones."""
    datos = pd.read_csv(directorio_datos_2016 / "externos_icc_original.csv")
    datos["Sentido"] = None

    ruta = tmp_path / "externos_sin_sentido.csv"
    datos.to_csv(ruta, index=False)

    estudio = crear_icc(datos_externos=ruta, filtrar_nan=filtrar_nan)

    matriz = estudio.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="faltante"
    )

    assert matriz.shape == (N_COMUNAS_2016, N_EXTERNAS_2016)
    assert np.asarray(matriz.columns.get_level_values("Sentido").isna()).all()
    assert estudio.matriz.normalizar_matriz().shape == (N_COMUNAS_2016, 0)
    assert estudio.matriz.parametros_normalizacion["exclusion"].eq("sin_sentido").all()

    with pytest.raises(ValueError, match="Sentido"):
        estudio.matriz.construir_matriz_datos(
            incluir_externos=True, incluir_encuesta=False, invalidos="error"
        )


def test_repetir_normalizacion_restablece_seleccion_y_pca(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Evitar resultados derivados de una normalización anterior."""
    icc_2016.reduccion.seleccion_variables(excluir=[])

    icc_2016.pca.construir_pca(
        varianza_minima=0.9, tipo_tratamiento="excluir_incompletos"
    )

    assert icc_2016.pca.componentes is not None

    icc_2016.matriz.normalizar_matriz()

    assert icc_2016.reduccion.matriz_seleccionada is None

    assert icc_2016.pca.componentes is None
    assert icc_2016.pca.modelo is None
    assert icc_2016.pca.cargas is None
    assert icc_2016.pca.autovalores is None
    assert icc_2016.pca.medias is None

    assert icc_2016.reduccion.variables_seleccionadas == ()
    assert icc_2016.reduccion.informacion_normalizada is None


def test_pipeline_conserva_identificadores_con_sentido(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Mantener los identificadores al seleccionar, ponderar y remuestrear."""
    seleccionada = icc_2016.reduccion.seleccion_variables(excluir=[])

    icc_2016.pca.construir_pca(varianza_minima=0.9)

    pesos = icc_2016.pca.obtener_pesos()

    pd.testing.assert_index_equal(pesos.index, seleccionada.columns)

    configuracion = ConfiguracionIndices(
        categorias={
            Variable.desde_tupla(variable): "Categoría de prueba"
            for variable in pesos.index
        },
        pesos_variables={
            Variable.desde_tupla(clave): float(peso) for clave, peso in pesos.items()
        },
    )

    indice = icc_2016.indices.calcular(configuracion)

    assert indice.notna().all()

    resumen = icc_2016.robustez.bootstrapping(
        n_muestras=2, configuracion=configuracion, semilla=42
    )

    pd.testing.assert_index_equal(resumen.index, normalizada_2016.index)
    pd.testing.assert_index_equal(
        icc_2016.robustez.pesos_bootstrap.index, seleccionada.columns
    )


@pytest.mark.parametrize("fuente", ["Externa", "Encuesta"])
def test_reprocesar_fuente_borra_normalizacion_anterior(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, fuente: str
) -> None:
    """No conservar parámetros de una matriz que dejó de estar vigente."""

    assert not icc_2016.matriz.parametros_normalizacion.empty

    if fuente == "Externa":
        icc_2016.matriz.tratar_fuente_externa(invalidos="error")
    else:
        icc_2016.matriz.tratar_fuente_encuesta(invalidos="error")

    assert icc_2016.matriz.matriz_completa is None
    assert icc_2016.matriz.matriz_completa_normalizada is None
    assert icc_2016.matriz.parametros_normalizacion.empty


@pytest.mark.parametrize("metodo_pesos", ["fijos", "pca"])
def test_reajustar_pca_solo_invalida_indices_que_dependen_de_el(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, metodo_pesos: str
) -> None:
    """Conservar índices de pesos fijos y descartar los ponderados por el PCA anterior."""
    icc_2016.pca.construir_pca()

    variables = [
        Variable.desde_tupla(clave) for clave in normalizada_2016.columns.to_list()
    ]
    configuracion = ConfiguracionIndices(
        categorias={variable: "Categoría de prueba" for variable in variables}
    )

    esperado = icc_2016.indices.calcular(
        configuracion, metodo_pesos=cast(Literal["fijos", "pca"], metodo_pesos)
    )

    icc_2016.pca.construir_pca(varianza_minima=0.5)

    resultado = icc_2016.indices.global_competitividad
    if metodo_pesos == "pca":
        assert resultado is None
    else:
        assert resultado is not None

        pd.testing.assert_series_equal(resultado, esperado)


@pytest.mark.parametrize("metodo_pesos", ["fijos", "pca"])
def test_calcular_desde_la_carga_equivale_al_pipeline_manual(
    icc_2016: ICC, crear_icc: Callable[[bool], ICC], metodo_pesos: str
) -> None:
    """Obtener el ICC sin preparar etapas y conservar los resultados intermedios."""
    metodo = cast(Literal["fijos", "pca"], metodo_pesos)
    manual = crear_icc(False)

    manual.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    manual.matriz.normalizar_matriz()

    if metodo == "pca":
        manual.pca.construir_pca()

    esperado = manual.indices.calcular(metodo_pesos=metodo)

    parametros = HiperparametrosICC(metodo_pesos_indices=metodo)

    resultado = icc_2016.calcular(parametros)

    pd.testing.assert_series_equal(resultado, esperado)

    assert resultado.notna().all() and resultado.between(0, 100).all()

    registro = icc_2016.hiperparametros

    assert registro.matriz is not None and registro.normalizacion is not None
    assert registro.seleccion == {"excluir": None}
    assert registro.indices is not None

    assert icc_2016.ejecucion.nivel_indices == "global"
    assert (icc_2016.pca.modelo is not None) == (metodo == "pca")
    assert icc_2016.indices.por_categoria is not None
    assert icc_2016.indices.por_subsistema is not None

    assert parametros.matriz is None and parametros.indices is None

    resultado.iloc[0] = -999

    assert icc_2016.indices.global_competitividad is not None

    assert icc_2016.indices.global_competitividad is not None
    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, esperado)


def test_calcular_conserva_las_decisiones_explicitas_y_completa_el_nivel_global(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Respetar límites, exclusiones, parámetros PCA y ponderaciones del escenario."""
    excluida = Variable.desde_tupla(normalizada_2016.columns[0])
    configuracion = ConfiguracionIndices(alpha=0.75)

    parametros = icc_2016.hiperparametros.copiar()
    parametros.seleccion = {"excluir": [excluida]}

    parametros.pca = {
        "varianza_minima": 0.65,
        "tipo_tratamiento": "exigir_completos",
    }

    parametros.indices = configuracion
    parametros.metodo_pesos_indices = "pca"

    entradas = EjecucionICC(nivel_indices="categoria")
    original = parametros.copiar()

    icc_2016.reduccion.seleccion_variables(excluir=[excluida])

    icc_2016.pca.construir_pca(varianza_minima=0.65)

    esperado = icc_2016.indices.calcular(configuracion, metodo_pesos="pca")

    resultado = icc_2016.calcular(parametros, ejecucion=entradas)

    pd.testing.assert_series_equal(resultado, esperado)

    assert parametros == original
    assert icc_2016.ejecucion.nivel_indices == "global"
    assert entradas.nivel_indices == "categoria"

    assert icc_2016.hiperparametros.normalizacion == original.normalizacion
    assert icc_2016.hiperparametros.seleccion == original.seleccion
    assert icc_2016.hiperparametros.pca == original.pca


def test_calcular_completa_las_etapas_del_registro_principal(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Usar las decisiones vigentes sin exigir una instancia alternativa."""
    icc_2016.indices.indice_categoria(alpha=0.7)
    parametros = icc_2016.hiperparametros

    esperado = Indices(icc_2016).calcular(ConfiguracionIndices(alpha=0.7))

    resultado = icc_2016.calcular()

    pd.testing.assert_series_equal(resultado, esperado)

    assert icc_2016.hiperparametros is parametros
    assert icc_2016.ejecucion.nivel_indices == "global"
    assert parametros.indices is not None and parametros.indices.alpha == 0.7


def test_calcular_fallido_conserva_el_analisis_y_los_parametros(
    icc_2016: ICC,
) -> None:
    """No adoptar etapas completadas cuando falla la configuración de índices."""
    esperado = icc_2016.calcular()

    matriz, indices = icc_2016.matriz, icc_2016.indices
    registro = icc_2016.hiperparametros
    decisiones = registro.copiar()

    alternativa = HiperparametrosICC(indices=ConfiguracionIndices(alpha=2))

    with pytest.raises(ValueError):
        icc_2016.calcular(alternativa)

    assert icc_2016.matriz is matriz and icc_2016.indices is indices
    assert icc_2016.hiperparametros is registro and registro == decisiones
    assert alternativa.matriz is None and alternativa.normalizacion is None
    assert indices.global_competitividad is not None

    assert indices.global_competitividad is not None
    pd.testing.assert_series_equal(indices.global_competitividad, esperado)


def test_calcular_solo_fuentes_externas(icc_2016: ICC) -> None:
    """Permitir estudios preliminares sin encuesta ni PCA."""
    parametros = HiperparametrosICC(
        matriz={
            "incluir_externos": True,
            "incluir_encuesta": False,
            "invalidos": "error",
        }
    )

    icc_2016.datos_encuesta = icc_2016.datos_encuesta.iloc[:0].copy()

    resultado = icc_2016.calcular(parametros)

    assert resultado.notna().all() and len(resultado) == N_COMUNAS_2016

    matriz = icc_2016.matriz.matriz_completa_normalizada

    assert matriz is not None and matriz.shape == (N_COMUNAS_2016, N_EXTERNAS_2016)
    assert set(matriz.columns.get_level_values("Fuente")) == {"Externa"}


@pytest.mark.parametrize("filtrar_nan", [False, True])
def test_construccion_sin_encuesta_equivale_a_excluirla(
    directorio_datos_2016: Path,
    icc_2016: ICC,
    filtrar_nan: bool,
    crear_icc: Callable[..., ICC],
) -> None:
    """Calcular y recalcular con datos externos sin crear archivos auxiliares."""
    estudio = crear_icc(incluir_encuesta=False, filtrar_nan=filtrar_nan)

    esperado = icc_2016.calcular(
        HiperparametrosICC(
            matriz={
                "incluir_externos": True,
                "incluir_encuesta": False,
                "invalidos": "error",
            }
        )
    )

    assert estudio.datos_encuesta.empty
    assert list(estudio.datos_encuesta.columns) == [
        "Unidad Territorial",
        "Pregunta",
        "Valor",
    ]
    assert estudio.preguntas_indices == {}

    pd.testing.assert_series_equal(estudio.calcular(), esperado)

    parametros = estudio.hiperparametros.copiar()
    parametros.filtrar_nan = not filtrar_nan

    estudio.recalcular(parametros)

    assert estudio.indices.global_competitividad is not None
    pd.testing.assert_series_equal(estudio.indices.global_competitividad, esperado)


def test_calcular_completa_pca_para_contribuciones(icc_2016: ICC) -> None:
    """Ajustar el modelo necesario para contribuciones aunque los pesos sean fijos."""
    parametros = HiperparametrosICC(
        contribuciones={"nivel": "subsistema", "categorias": None}
    )

    icc_2016.calcular(parametros)

    assert icc_2016.pca.modelo is not None
    assert icc_2016.hiperparametros.pca is not None
    assert icc_2016.hiperparametros.metodo_pesos_indices == "fijos"
    assert icc_2016.hiperparametros.contribuciones == parametros.contribuciones
