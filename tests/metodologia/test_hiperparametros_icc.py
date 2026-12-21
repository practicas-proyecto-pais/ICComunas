"""Registro, aislamiento y reejecución de las decisiones del pipeline de 2016."""

from collections.abc import Callable
from dataclasses import is_dataclass
from pathlib import Path
from threading import Lock
from typing import Literal, cast

import numpy as np
import pandas as pd
import pytest

from src import ICC, EjecucionICC, HiperparametrosICC
from src._configuracion_indices import ConfiguracionIndices
from src._tipos import Variable
from tests.conftest import (
    N_COMUNAS_2016,
    N_EXTERNAS_2016,
    N_INDICADORES_2016,
    N_RESPUESTAS_2016,
    N_RESPUESTAS_VALIDAS_2016,
)


def _configurar_indices(icc: ICC, matriz: pd.DataFrame) -> None:
    """Preparar un análisis con pesos PCA y categorías explícitas de prueba."""
    icc.reduccion.seleccion_variables(excluir=[])

    icc.pca.construir_pca(varianza_minima=0.9)

    categorias = {
        variable: "Categoría de prueba"
        for variable in map(Variable.desde_tupla, matriz.columns)
    }

    icc.indices.calcular(
        ConfiguracionIndices(categorias=categorias), metodo_pesos="pca"
    )


def test_registro_aislado_y_copias_profundas(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    limites_encuesta: dict[Variable, tuple[float, float]],
) -> None:
    """Copiar mapeos y argumentos sin compartirlos con consumidores o escenarios."""

    assert is_dataclass(icc_2016.hiperparametros)

    registro = icc_2016.hiperparametros

    assert registro.matriz == {
        "incluir_externos": True,
        "incluir_encuesta": True,
        "invalidos": "error",
    }
    assert registro.normalizacion is not None

    original = dict(registro.normalizacion["limites"] or {})
    copia = registro.copiar()

    assert copia.normalizacion is not None

    limites_copiados = copia.normalizacion["limites"]

    assert isinstance(limites_copiados, dict)

    # Modificamos el contenido del mapeo para detectar también copias superficiales
    variable = next(iter(limites_copiados))
    limites_copiados[variable] = (0.0, 10.0)
    limites_encuesta.clear()

    assert registro.normalizacion["limites"] == original
    assert HiperparametrosICC().matriz is None


def test_cada_etapa_registra_argumentos_exitosos(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Registrar opciones explícitas y predeterminadas, y conservarlas tras invalidar."""
    # Comprobamos el registro con tres indicadores sin repetir el estudio de asociaciones
    datos = normalizada_2016.iloc[:, :3].copy()
    icc_2016.matriz.matriz_completa_normalizada = datos

    icc_2016.reduccion.analisis_correlacion(umbral=0.8, min_observaciones=4)
    icc_2016.reduccion.analisis_informacion(n_neighbors=3, semilla=17, normalizar=False)

    _configurar_indices(icc_2016, datos)

    icc_2016.pca.obtener_contribuciones(nivel="variable")

    registro = icc_2016.hiperparametros

    assert registro.correlacion is not None and registro.correlacion["umbral"] == 0.8
    assert registro.informacion is not None and registro.informacion["n_neighbors"] == 3
    assert registro.informacion["semilla"] == 17

    assert registro.seleccion == {"excluir": []}
    assert registro.pca is not None and registro.pca["varianza_minima"] == 0.9
    assert registro.contribuciones == {"nivel": "variable", "categorias": None}

    assert registro.indices is not None
    assert registro.metodo_pesos_indices == "pca"

    with pytest.raises(ValueError):
        icc_2016.pca.construir_pca(varianza_minima=2.0)

    assert registro.pca["varianza_minima"] == 0.9

    icc_2016.matriz.normalizar_matriz()

    assert icc_2016.pca.componentes is None
    assert registro.pca["varianza_minima"] == 0.9


def test_recalcular_repite_diagnosticos_con_omisiones_distintas(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    limites_encuesta: dict[Variable, tuple[float, float]],
) -> None:
    """Reproducir los pares de cada diagnóstico con sus propias omisiones."""
    variables = [Variable.desde_tupla(clave) for clave in normalizada_2016.columns]
    omitir_correlacion = variables[3:]
    omitir_informacion = variables[4:]

    icc_2016.reduccion.analisis_correlacion(umbral=0, omitir=omitir_correlacion)
    icc_2016.reduccion.analisis_informacion(semilla=17, omitir=omitir_informacion)

    correlacion = icc_2016.reduccion.pares_correlacion.copy()
    informacion = icc_2016.reduccion.pares_informacion.copy()
    assert len(correlacion) == 3
    assert len(informacion) == 6

    omitir_correlacion.clear()
    omitir_informacion.clear()

    icc_2016.matriz.normalizar_matriz(limites=limites_encuesta)
    assert icc_2016.reduccion.pares_correlacion.empty
    assert icc_2016.reduccion.pares_informacion.empty

    icc_2016.recalcular()

    registro = icc_2016.hiperparametros
    assert registro.correlacion is not None
    assert registro.informacion is not None
    assert registro.correlacion.get("omitir") == variables[3:]
    assert registro.informacion.get("omitir") == variables[4:]

    pd.testing.assert_frame_equal(icc_2016.reduccion.pares_correlacion, correlacion)
    pd.testing.assert_frame_equal(icc_2016.reduccion.pares_informacion, informacion)


def test_recalcular_reproduce_resultados_y_conserva_propietario(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Repetir decisiones sin cambiar resultados ni dejar padres de copias internas."""
    _configurar_indices(icc_2016, normalizada_2016)

    esperado = cast(pd.Series, icc_2016.indices.global_competitividad).copy()
    registro = icc_2016.hiperparametros

    icc_2016.recalcular()

    assert icc_2016.hiperparametros is registro

    indice = icc_2016.indices.global_competitividad

    assert indice is not None

    pd.testing.assert_series_equal(indice, esperado)

    for etapa in (
        icc_2016.matriz,
        icc_2016.reduccion,
        icc_2016.pca,
        icc_2016.indices,
        icc_2016.robustez,
    ):
        assert etapa.padre is icc_2016

    assert registro.pca is not None

    registro.pca["varianza_minima"] = 0.5

    icc_2016.recalcular()

    assert registro.pca is not None and registro.pca["varianza_minima"] == 0.5

    resultado = icc_2016.indices.global_competitividad

    assert resultado is not None
    assert not np.allclose(resultado, esperado)


def test_recalculo_descarta_resultados_anteriores_sin_copiarlos(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Recalcular aunque un resultado descartable contenga objetos no copiables."""
    _configurar_indices(icc_2016, normalizada_2016)

    esperado = cast(pd.Series, icc_2016.indices.global_competitividad).copy()
    anterior = icc_2016.robustez

    anterior.indices_bootstrap.attrs["recurso_no_copiable"] = Lock()

    icc_2016.recalcular()

    assert icc_2016.indices.global_competitividad is not None

    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, esperado)

    assert icc_2016.robustez is not anterior
    assert icc_2016.robustez.indices_bootstrap.empty
    assert not icc_2016.robustez.indices_bootstrap.attrs


def test_error_en_estado_temporal_conserva_fuentes_metadatos_y_resultados(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Conservar el estado principal aunque un cálculo temporal escriba y falle."""
    _configurar_indices(icc_2016, normalizada_2016)

    matriz, indices, registro = (
        icc_2016.matriz,
        icc_2016.indices,
        icc_2016.hiperparametros,
    )
    fuente = icc_2016.datos_externos.copy()
    original_sentido = icc_2016.preguntas_indices["1"]["Sentido"]

    def fallar(estudio: ICC, decisiones: HiperparametrosICC) -> None:
        """Modificar el estado temporal y fallar para comprobar la conservación del principal."""
        estudio.datos_externos.iat[0, 0] = "Unidad temporal"
        estudio._externos_sin_filtrar.iat[0, 0] = "Original temporal"

        estudio.preguntas_indices["1"]["Sentido"] = "negativo"

        estudio.datos_comunas.clear()
        estudio._registro_comunas.clear()

        assert decisiones.normalizacion is not None

        estudio.hiperparametros.normalizacion = None
        raise ValueError("Cálculo temporal fallido")

    monkeypatch.setattr(ICC, "_recalcular_etapas", fallar)

    with pytest.raises(ValueError, match="temporal fallido"):
        icc_2016.recalcular()

    assert icc_2016.matriz is matriz and icc_2016.indices is indices
    assert icc_2016.hiperparametros is registro and registro.normalizacion is not None

    pd.testing.assert_frame_equal(icc_2016.datos_externos, fuente)
    pd.testing.assert_frame_equal(icc_2016._externos_sin_filtrar, fuente)

    assert icc_2016.preguntas_indices["1"]["Sentido"] == original_sentido
    assert icc_2016.datos_comunas and icc_2016._registro_comunas


def test_recalculo_no_conserva_fuentes_desactivadas(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Reconstruir solo las fuentes seleccionadas sin arrastrar matrices anteriores."""
    alternativa = icc_2016.hiperparametros.copiar()

    assert alternativa.matriz is not None
    assert alternativa.normalizacion is not None

    alternativa.matriz["incluir_encuesta"] = False
    alternativa.normalizacion["limites"] = None

    icc_2016.recalcular(alternativa)

    matriz = icc_2016.matriz.matriz_completa_normalizada

    assert matriz is not None and matriz.shape == (N_COMUNAS_2016, N_EXTERNAS_2016)
    assert set(matriz.columns.get_level_values("Fuente")) == {"Externa"}


@pytest.mark.parametrize("nivel", ["categoria", "subsistema"])
def test_recalculo_respeta_indices_parciales_y_copia_de_mapeos(
    icc_2016: ICC,
    normalizada_2016: pd.DataFrame,
    nivel: Literal["categoria", "subsistema"],
) -> None:
    """Conservar el nivel invocado y aislar categorías y pesos del llamante."""
    categorias = {
        variable: "Categoría de prueba"
        for variable in map(Variable.desde_tupla, normalizada_2016.columns)
    }

    icc_2016.pca.construir_pca()
    icc_2016.indices.calcular(
        ConfiguracionIndices(categorias=categorias, alpha=0.7), metodo_pesos="pca"
    )
    esperado = (
        icc_2016.indices.por_categoria
        if nivel == "categoria"
        else icc_2016.indices.por_subsistema
    )
    assert esperado is not None
    esperado = esperado.copy()

    categorias.clear()
    pesos = icc_2016.indices.pesos_variables.copy()

    icc_2016.recalcular(ejecucion=EjecucionICC(nivel_indices=nivel))
    assert icc_2016.ejecucion.nivel_indices == nivel

    icc_2016.recalcular()

    resultado = (
        icc_2016.indices.por_categoria
        if nivel == "categoria"
        else icc_2016.indices.por_subsistema
    )

    assert resultado is not None

    pd.testing.assert_frame_equal(resultado, esperado)

    if nivel == "categoria":
        assert icc_2016.indices.por_subsistema is None

    assert icc_2016.hiperparametros.metodo_pesos_indices == "pca"
    assert icc_2016.hiperparametros.indices is not None
    assert icc_2016.hiperparametros.indices.pesos_variables is None
    pd.testing.assert_series_equal(icc_2016.indices.pesos_variables, pesos)
    assert icc_2016.indices.global_competitividad is None


def test_carga_con_hiperparametros_y_variacion_del_filtrado(
    directorio_datos_2016: Path, crear_icc: Callable[..., ICC]
) -> None:
    """Copiar configuraciones de entrada y poder recuperar filas filtradas al cargar."""
    parametros = HiperparametrosICC(filtrar_nan=True)
    icc = crear_icc(hiperparametros=parametros)

    assert len(icc.datos_encuesta) == N_RESPUESTAS_VALIDAS_2016
    assert icc.hiperparametros is not parametros

    icc.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=True, invalidos="error"
    )

    icc.hiperparametros.filtrar_nan = False

    icc.recalcular()

    assert len(icc.datos_encuesta) == N_RESPUESTAS_2016
    assert icc.matriz.matriz_completa is not None
    assert icc.matriz.matriz_completa.shape == (N_COMUNAS_2016, N_INDICADORES_2016)
    assert parametros.filtrar_nan is True


@pytest.mark.parametrize("etapa", ["categoria", "global", "pca"])
def test_nuevo_analisis_sin_seleccion_no_reutiliza_exclusiones_antiguas(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, etapa: str
) -> None:
    """Registrar el retorno al total para que el recálculo reproduzca el análisis."""
    excluida = Variable.desde_tupla(normalizada_2016.columns[0])
    icc_2016.reduccion.seleccion_variables(excluir=[excluida])

    icc_2016.matriz.normalizar_matriz()

    assert icc_2016.hiperparametros.seleccion == {"excluir": [excluida]}

    esperado: pd.DataFrame | pd.Series
    if etapa == "pca":
        esperado = icc_2016.pca.construir_pca()
    elif etapa == "categoria":
        esperado = icc_2016.indices.indice_categoria()
    else:
        esperado = icc_2016.indices.calcular()

    assert icc_2016.hiperparametros.seleccion is None

    icc_2016.recalcular()

    if etapa == "pca":
        resultado = icc_2016.pca.componentes
    elif etapa == "categoria":
        resultado = icc_2016.indices.por_categoria
    else:
        resultado = icc_2016.indices.global_competitividad

    assert resultado is not None

    if isinstance(esperado, pd.Series):
        assert isinstance(resultado, pd.Series)

        pd.testing.assert_series_equal(resultado, esperado)
    else:
        assert isinstance(resultado, pd.DataFrame)

        pd.testing.assert_frame_equal(resultado, esperado)


def test_analisis_fallido_no_borra_la_seleccion_registrada(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Sincronizar las exclusiones únicamente después de un análisis exitoso."""
    excluida = Variable.desde_tupla(normalizada_2016.columns[0])
    icc_2016.reduccion.seleccion_variables(excluir=[excluida])

    icc_2016.matriz.normalizar_matriz()

    with pytest.raises(ValueError):
        icc_2016.indices.calcular(ConfiguracionIndices(alpha=2))

    assert icc_2016.hiperparametros.seleccion == {"excluir": [excluida]}


def test_matriz_explicita_no_borra_el_plan_de_seleccion(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Conservar decisiones previas cuando la entrada alternativa es independiente."""
    excluida = Variable.desde_tupla(normalizada_2016.columns[0])
    icc_2016.reduccion.seleccion_variables(excluir=[excluida])

    icc_2016.matriz.normalizar_matriz()

    esperado = icc_2016.indices.calcular(matriz=normalizada_2016)

    assert icc_2016.hiperparametros.seleccion == {"excluir": [excluida]}

    icc_2016.recalcular()

    assert icc_2016.indices.global_competitividad is not None

    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, esperado)
