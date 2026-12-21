"""Separación de decisiones metodológicas, entradas alternativas y resultados."""

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import pandas as pd
import pytest

from src import ICC, EjecucionICC, HiperparametrosICC
from src._configuracion_indices import ConfiguracionIndices


def test_pca_no_registra_matrices_ni_pesos_aprendidos_en_los_hiperparametros(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Separar las entradas y los pesos calculados de las decisiones solicitadas."""
    datos = normalizada_2016.iloc[:, :3].copy()
    configuracion = ConfiguracionIndices(alpha=0.3)

    icc_2016.pca.construir_pca(matriz=datos)

    esperado = icc_2016.indices.calcular(
        configuracion, matriz=datos, metodo_pesos="pca"
    )

    registro = icc_2016.hiperparametros

    assert registro.indices is not None
    assert registro.indices == configuracion
    assert registro.indices.pesos_variables is None
    assert registro.pca == {
        "varianza_minima": 0.9,
        "tipo_tratamiento": "exigir_completos",
    }

    assert not icc_2016.indices.pesos_variables.empty
    assert icc_2016.ejecucion.matriz_pca is not datos
    assert icc_2016.ejecucion.matriz_indices is not datos
    assert not {"matriz_indices", "nivel_indices", "escenario_bootstrap"}.intersection(
        campo.name for campo in fields(HiperparametrosICC)
    )

    icc_2016.recalcular()

    assert icc_2016.indices.global_competitividad is not None

    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, esperado)

    assert registro.indices is not None
    assert registro.indices.pesos_variables is None


def test_copiar_decisiones_no_copia_datos_alternativos(
    icc_2016: ICC, normalizada_2016: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copiar una configuración sin recorrer matrices ni resultados del estudio."""
    datos = normalizada_2016.iloc[:, :3].copy()

    icc_2016.pca.construir_pca(matriz=datos)

    def impedir_copia(_matriz: pd.DataFrame, _memoria: object) -> pd.DataFrame:
        """Detectar una copia de matrices al duplicar únicamente las decisiones."""
        raise AssertionError("La copia de hiperparámetros no debe copiar matrices")

    monkeypatch.setattr(pd.DataFrame, "__deepcopy__", impedir_copia)

    assert icc_2016.hiperparametros.copiar() == icc_2016.hiperparametros


def test_ejecucion_alternativa_aisla_datos_y_conserva_la_identidad_del_registro(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Repetir otras entradas sin compartirlas con el llamante ni perder registros."""
    matriz = normalizada_2016.iloc[:, :3].copy()
    entradas = EjecucionICC(matriz_pca=matriz, matriz_indices=matriz)

    parametros = icc_2016.hiperparametros.copiar()
    parametros.metodo_pesos_indices = "pca"

    registro, ejecucion = icc_2016.hiperparametros, icc_2016.ejecucion

    esperado = icc_2016.calcular(parametros, ejecucion=entradas)

    assert icc_2016.hiperparametros is registro
    assert icc_2016.ejecucion is ejecucion
    assert ejecucion.matriz_indices is not matriz and ejecucion.matriz_pca is not matriz

    matriz.iloc[:, :] = 0.0

    copia = ejecucion.copiar()

    assert copia.matriz_indices is not None

    copia.matriz_indices.iloc[:, :] = 100.0

    icc_2016.recalcular()

    assert icc_2016.indices.global_competitividad is not None

    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, esperado)


def test_recalculo_fallido_no_confirma_entradas_ni_decisiones_alternativas(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Conservar ambos registros y los resultados cuando una entrada no es válida."""
    esperado = icc_2016.indices.calcular()

    registro, ejecucion = icc_2016.hiperparametros, icc_2016.ejecucion
    anterior = registro.copiar()

    entrada = normalizada_2016.copy()
    entrada.iloc[0, 0] = -1.0

    decisiones = registro.copiar()
    decisiones.indices = ConfiguracionIndices(alpha=0.7)

    with pytest.raises(ValueError, match="entre 0 y 100"):
        icc_2016.recalcular(decisiones, ejecucion=EjecucionICC(matriz_indices=entrada))

    assert icc_2016.hiperparametros is registro and registro == anterior
    assert icc_2016.ejecucion is ejecucion and ejecucion.matriz_indices is None
    assert icc_2016.indices.global_competitividad is not None

    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, esperado)


def test_cargar_estudio_aisla_el_registro_de_ejecucion(
    directorio_datos_2016: Path, crear_icc: Callable[..., ICC]
) -> None:
    """No compartir las matrices alternativas recibidas en el constructor."""
    matriz = pd.DataFrame({"entrada": [1.0, 2.0]})
    entradas = EjecucionICC(matriz_pca=matriz)

    icc = crear_icc(ejecucion=entradas)

    matriz.iloc[:, :] = 0.0

    assert icc.ejecucion is not entradas and icc.ejecucion.matriz_pca is not None
    assert icc.ejecucion.matriz_pca["entrada"].to_list() == [1.0, 2.0]


def test_escenarios_de_sensibilidad_se_registran_fuera_de_los_hiperparametros(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Aislar el diseño del experimento y no sustituirlo si falla una comparación."""
    icc_2016.indices.calcular()

    escenarios = {
        "base": ConfiguracionIndices(),
        "alternativa": ConfiguracionIndices(alpha=0.7),
    }

    esperado = icc_2016.robustez.sensibilidad(escenarios, referencia="base")

    escenarios.clear()

    guardados = icc_2016.ejecucion.configuraciones_sensibilidad

    assert guardados is not None and set(guardados) == {"base", "alternativa"}
    assert icc_2016.hiperparametros.sensibilidad == {"referencia": "base"}

    with pytest.raises(ValueError):
        icc_2016.robustez.sensibilidad(
            {"base": ConfiguracionIndices(), "invalida": ConfiguracionIndices(alpha=2)},
            referencia="base",
        )

    assert icc_2016.ejecucion.configuraciones_sensibilidad is guardados
    assert icc_2016.hiperparametros.sensibilidad == {"referencia": "base"}

    pd.testing.assert_frame_equal(icc_2016.robustez.resultados_sensibilidad, esperado)


def test_bootstrap_separa_opciones_y_evaluador_y_permite_repetirlos(
    icc_2016: ICC, normalizada_2016: pd.DataFrame
) -> None:
    """Repetir un estimador personalizado usando sus opciones y entradas registradas."""
    icc_2016.indices.calcular()

    def estimar(_muestra: pd.DataFrame, original: pd.DataFrame) -> pd.Series:
        """Evaluar las unidades originales con su primera variable para repetir el bootstrap."""
        return original.iloc[:, 0].copy()

    configuracion = ConfiguracionIndices(alpha=0.7)

    esperado = icc_2016.robustez.bootstrapping(
        n_muestras=3, estimador=estimar, configuracion=configuracion
    )

    opciones = icc_2016.hiperparametros.bootstrap
    entradas = icc_2016.ejecucion

    assert opciones is not None and "estimador" not in opciones
    assert "configuracion" not in opciones
    assert entradas.estimador_bootstrap is estimar
    assert entradas.configuracion_bootstrap == configuracion

    repetido = icc_2016.robustez.bootstrapping(
        **opciones,
        estimador=entradas.estimador_bootstrap,
        configuracion=entradas.configuracion_bootstrap,
        hiperparametros=entradas.escenario_bootstrap,
    )

    pd.testing.assert_frame_equal(repetido, esperado)
