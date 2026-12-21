"""Verificar perfiles comunales, transformación logarítmica y jerarquías reproducibles."""

from copy import deepcopy
from typing import Literal, cast

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from src import ICC, HiperparametrosICC, Variable
from src._constantes import NIVELES_VARIABLE
from src._tipos import ValorMetadato
from src.clustering import Clustering


def _establecer_perfil(icc: ICC, datos: pd.DataFrame) -> None:
    """Preparar atributos controlados y una matriz cuyos indicadores no se utilizan."""
    datos.index = datos.index.map(str)
    icc.datos_comunas = cast(
        dict[str, dict[str, ValorMetadato]], datos.to_dict(orient="index")
    )
    columnas = pd.MultiIndex.from_tuples(
        [Variable("Prueba", "Externa", "ICC", "positivo", "Prueba").como_tupla()],
        names=NIVELES_VARIABLE,
    )
    icc.matriz.matriz_completa = pd.DataFrame(0.0, index=datos.index, columns=columnas)


@pytest.fixture
def perfil(icc_2016: ICC) -> pd.DataFrame:
    """Definir dos pares separados de comunas y una característica constante."""
    datos = pd.DataFrame({"x": [0.0, 1.0, 99.0, 100.0], "constante": 7.0})
    _establecer_perfil(icc_2016, datos)
    return datos


def test_ward_y_silhouette_coinciden_con_calculo_manual(
    icc_2016: ICC, perfil: pd.DataFrame
) -> None:
    """Contrastar la jerarquía con las distancias de cuatro puntos conocidos."""
    grupos = icc_2016.clustering.clustering_jerarquico(2)
    assert grupos.iloc[0] == grupos.iloc[1]
    assert grupos.iloc[2] == grupos.iloc[3]
    assert grupos.iloc[0] != grupos.iloc[2]

    np.testing.assert_allclose(
        icc_2016.clustering.enlaces["Distancia"],
        np.array([1, 1, np.sqrt(2) * 99]) / np.sqrt(2450.5),
    )
    assert icc_2016.clustering.silhouette == pytest.approx(
        0.5 * (98.5 / 99.5 + 97.5 / 98.5)
    )
    assert icc_2016.clustering.enlaces["Cantidad"].tolist() == [2, 2, 4]
    assert len(icc_2016.clustering.variables_constantes) == 1
    np.testing.assert_allclose(
        icc_2016.clustering.perfiles.to_numpy(), perfil.groupby(grupos).mean()
    )


def test_logaritmo_y_perfiles_en_unidades_originales(icc_2016: ICC) -> None:
    """Reproducir la jerarquía manual sin transformar los valores guardados."""
    datos = pd.DataFrame({"x": np.exp([0.0, 1.0, 99.0, 100.0])})
    _establecer_perfil(icc_2016, datos)
    originales = deepcopy(icc_2016.datos_comunas)
    logaritmos = ["x"]
    grupos = icc_2016.clustering.clustering_jerarquico(2, logaritmos=logaritmos)
    np.testing.assert_allclose(
        icc_2016.clustering.enlaces["Distancia"],
        np.array([1, 1, np.sqrt(2) * 99]) / np.sqrt(2450.5),
    )
    np.testing.assert_allclose(
        icc_2016.clustering.perfiles.iloc[:, 0], datos["x"].groupby(grupos).mean()
    )
    assert icc_2016.datos_comunas == originales
    logaritmos.clear()
    assert icc_2016.hiperparametros.clustering is not None
    assert icc_2016.hiperparametros.clustering["logaritmos"] == ["x"]


def test_indicadores_y_seleccion_no_definen_los_grupos(
    icc_2016: ICC, perfil: pd.DataFrame
) -> None:
    """Conservar grupos al cambiar indicadores y restablecer etapas del índice."""
    esperado = icc_2016.clustering.clustering_jerarquico(2)
    assert icc_2016.matriz.matriz_completa is not None
    icc_2016.matriz.matriz_completa.iloc[:, 0] = np.arange(len(perfil), dtype=float)
    icc_2016.matriz.normalizar_matriz()
    icc_2016.reduccion.seleccion_variables(excluir=[])
    assert icc_2016.clustering.grupos is not None
    pd.testing.assert_series_equal(icc_2016.clustering.grupos, esperado)
    pd.testing.assert_series_equal(
        icc_2016.clustering.clustering_jerarquico(2), esperado
    )
    assert icc_2016.pca.modelo is None


@pytest.mark.parametrize("cambio", ["perfil", "unidades", "sin_matriz"])
def test_cambiar_entradas_invalida_resultados(
    icc_2016: ICC, perfil: pd.DataFrame, cambio: str
) -> None:
    """Detectar modificaciones del perfil incluso en diccionarios anidados."""
    icc_2016.clustering.clustering_jerarquico(2)
    if cambio == "perfil":
        icc_2016.datos_comunas["0"]["x"] = 40.0
    elif cambio == "unidades":
        assert icc_2016.matriz.matriz_completa is not None
        icc_2016.matriz.matriz_completa = icc_2016.matriz.matriz_completa.iloc[1:]
    else:
        icc_2016.matriz.matriz_completa = None

    assert icc_2016.clustering.grupos is None
    assert icc_2016.clustering.enlaces.empty
    assert icc_2016.clustering.perfiles.empty
    assert icc_2016.clustering.silhouette is None
    assert icc_2016.hiperparametros.clustering is not None


def test_ausencias_no_se_imputan(icc_2016: ICC) -> None:
    """Excluir únicamente las comunas incompletas del perfil."""
    datos = pd.DataFrame({"x": [1.0, np.nan, 10.0, 11.0]})
    _establecer_perfil(icc_2016, datos)
    with pytest.raises(ValueError, match="ausentes"):
        icc_2016.clustering.clustering_jerarquico(2)

    grupos = icc_2016.clustering.clustering_jerarquico(
        2, tipo_tratamiento="excluir_incompletos", logaritmos=["x"]
    )
    assert grupos.index.tolist() == ["0", "2", "3"]
    assert icc_2016.clustering.unidades_excluidas == ("1",)
    pd.testing.assert_frame_equal(
        pd.DataFrame.from_dict(icc_2016.datos_comunas, orient="index"), datos
    )


@pytest.mark.parametrize("logaritmos", [["inexistente"], ["x"]])
def test_logaritmos_invalidos_conservan_el_ajuste(
    icc_2016: ICC, perfil: pd.DataFrame, logaritmos: list[str]
) -> None:
    """Rechazar nombres desconocidos y valores cero de forma transaccional."""
    esperado = icc_2016.clustering.clustering_jerarquico(2)
    registro = icc_2016.hiperparametros.clustering
    with pytest.raises(ValueError):
        icc_2016.clustering.clustering_jerarquico(2, logaritmos=logaritmos)

    assert icc_2016.clustering.grupos is not None
    pd.testing.assert_series_equal(icc_2016.clustering.grupos, esperado)
    assert icc_2016.hiperparametros.clustering is registro


def test_etiquetas_codigos_booleanos_y_comunas_ajenas_se_excluyen(
    icc_2016: ICC, perfil: pd.DataFrame
) -> None:
    """Mantener únicamente características numéricas de las unidades de la matriz."""
    for ficha in icc_2016.datos_comunas.values():
        ficha.update({"Codigo": 123, "Región": 3, "Nombre": "Texto", "Capital": True})

    icc_2016.datos_comunas["Ajena"] = {"x": 12345}
    grupos = icc_2016.clustering.clustering_jerarquico(2)
    assert grupos.index.equals(perfil.index)
    assert set(icc_2016.clustering.perfiles.columns.get_level_values("Variable")) == {
        "x",
        "constante",
    }


@pytest.mark.parametrize("n_grupos", [0, -1, 5, True, 2.5, float("nan")])
def test_cortes_invalidos_conservan_resultados(
    icc_2016: ICC, perfil: pd.DataFrame, n_grupos: object
) -> None:
    """Validar el corte antes de reemplazar los resultados."""
    esperado = icc_2016.clustering.clustering_jerarquico(2)
    with pytest.raises(ValueError, match="n_grupos"):
        icc_2016.clustering.clustering_jerarquico(cast(int, n_grupos))

    assert icc_2016.clustering.grupos is not None
    pd.testing.assert_series_equal(icc_2016.clustering.grupos, esperado)


@pytest.mark.parametrize("n_grupos", [1, 4])
def test_cortes_extremos(icc_2016: ICC, perfil: pd.DataFrame, n_grupos: int) -> None:
    """Admitir uno o n grupos con silhouette indefinido."""
    assert icc_2016.clustering.clustering_jerarquico(n_grupos).nunique() == n_grupos
    assert pd.isna(icc_2016.clustering.silhouette)


@pytest.mark.parametrize("enlace", ["ward", "complete", "average", "single"])
def test_enlaces_admitidos(icc_2016: ICC, perfil: pd.DataFrame, enlace: str) -> None:
    """Construir una jerarquía finita con cada enlace permitido."""
    grupos = icc_2016.clustering.clustering_jerarquico(
        2, enlace=cast(Literal["ward", "complete", "average", "single"], enlace)
    )
    assert grupos.nunique() == 2
    assert np.isfinite(icc_2016.clustering.enlaces.to_numpy()).all()


def test_sugerencia_no_modifica_el_ajuste(icc_2016: ICC, perfil: pd.DataFrame) -> None:
    """Evaluar cortes sin reemplazar el análisis principal."""
    esperado = icc_2016.clustering.clustering_jerarquico(3)
    enlaces = icc_2016.clustering.enlaces
    n_grupos, puntuaciones = icc_2016.clustering.obtener_numero_grupos()
    assert n_grupos == 2
    assert puntuaciones.index.tolist() == [2, 3]
    assert puntuaciones.loc[2] == pytest.approx(0.5 * (98.5 / 99.5 + 97.5 / 98.5))
    assert icc_2016.clustering.enlaces is enlaces
    assert icc_2016.clustering.grupos is not None
    pd.testing.assert_series_equal(icc_2016.clustering.grupos, esperado)


def test_calcular_y_recalcular_reproducen_perfil_y_logaritmos(icc_2016: ICC) -> None:
    """Repetir el clustering registrado sin requerir PCA."""
    decisiones = HiperparametrosICC(
        clustering={
            "n_grupos": 3,
            "enlace": "ward",
            "distancia": "euclidean",
            "logaritmos": ["Población"],
            "tipo_tratamiento": "excluir_incompletos",
        }
    )
    indice = icc_2016.calcular(decisiones)
    grupos = icc_2016.clustering.grupos
    enlaces = icc_2016.clustering.enlaces.copy()
    assert grupos is not None and icc_2016.pca.modelo is None
    opciones = icc_2016.hiperparametros.copiar()
    assert opciones.clustering is not None
    opciones.clustering["n_grupos"] = 999
    with pytest.raises(ValueError):
        icc_2016.recalcular(opciones)

    assert icc_2016.indices.global_competitividad is not None
    pd.testing.assert_series_equal(icc_2016.indices.global_competitividad, indice)
    icc_2016.recalcular()
    assert icc_2016.clustering.grupos is not None
    pd.testing.assert_series_equal(icc_2016.clustering.grupos, grupos)
    pd.testing.assert_frame_equal(icc_2016.clustering.enlaces, enlaces)
    assert icc_2016.clustering.padre is icc_2016


def test_ajuste_auxiliar_no_registra_decisiones(
    icc_2016: ICC, perfil: pd.DataFrame
) -> None:
    """Ajustar una etapa auxiliar sin modificar el registro del estudio."""
    assert Clustering(icc_2016).clustering_jerarquico(2).nunique() == 2
    assert icc_2016.clustering.grupos is None
    assert icc_2016.hiperparametros.clustering is None


def test_dendrograma_no_reajusta(
    icc_2016: ICC, perfil: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Representar la jerarquía existente sin recalcular sus fusiones."""
    with pytest.raises(RuntimeError, match="Primero ajuste"):
        icc_2016.clustering.graficar_dendrograma()

    icc_2016.clustering.clustering_jerarquico(2)

    def impedir_ajuste(*_args: object, **_kwargs: object) -> None:
        """Detectar cualquier reajuste al dibujar el dendrograma."""
        raise AssertionError("No se debe reajustar el modelo")

    monkeypatch.setattr("src.clustering.AgglomerativeClustering.fit", impedir_ajuste)
    ax = icc_2016.clustering.graficar_dendrograma()
    try:
        assert {t.get_text() for t in ax.get_xticklabels()} == set(
            map(str, perfil.index)
        )
    finally:
        plt.close(cast(Figure, ax.figure))


def test_colores_respetan_corte_con_fusiones_empatadas(
    icc_2016: ICC, perfil: pd.DataFrame
) -> None:
    """Colorear por pertenencia real aunque un umbral de altura no separe el corte."""
    etapa = icc_2016.clustering
    grupos = etapa.clustering_jerarquico(3)
    assert etapa.enlaces["Distancia"].iloc[0] == etapa.enlaces["Distancia"].iloc[1]
    ax = etapa.graficar_dendrograma(orientacion="right")
    try:
        assert len(etapa.colores_grupos) == 3
        for texto in ax.get_yticklabels():
            assert (
                texto.get_color()
                == etapa.colores_grupos[int(grupos.loc[texto.get_text()])]
            )
    finally:
        plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize("orientacion", ["top", "left"])
def test_arbol_completo_conserva_fusiones_y_colores(
    icc_2016: ICC, perfil: pd.DataFrame, orientacion: str
) -> None:
    """Mostrar todas las comunas y las alturas originales en cada orientación."""
    etapa = icc_2016.clustering
    grupos = etapa.clustering_jerarquico(2)
    enlaces = etapa.enlaces.copy()
    ax = etapa.graficar_dendrograma(
        orientacion=cast(Literal["top", "left"], orientacion)
    )
    try:
        vertical = orientacion in ("top", "bottom")
        textos = ax.get_xticklabels() if vertical else ax.get_yticklabels()
        assert {t.get_text() for t in textos} == set(grupos.index)
        for texto in textos:
            assert (
                texto.get_color()
                == etapa.colores_grupos[int(grupos.loc[texto.get_text()])]
            )

        altura = max(
            float(
                np.asarray(cast(LineCollection, c).get_segments())[
                    :, :, 1 if vertical else 0
                ].max()
            )
            for c in ax.collections
        )
        assert altura == pytest.approx(np.sqrt(2) * 99 / np.sqrt(2450.5))
        pd.testing.assert_frame_equal(etapa.enlaces, enlaces)
        assert etapa.grupos is not None
        pd.testing.assert_series_equal(etapa.grupos, grupos)
    finally:
        plt.close(cast(Figure, ax.figure))


@pytest.mark.parametrize("usar_log", [False, True])
def test_perfil_comparado_coincide_con_calculo_manual(
    icc_2016: ICC, usar_log: bool
) -> None:
    """Comparar medias en la escala del ajuste, excluyendo la constante."""
    valores = np.array([0.0, 1.0, 99.0, 100.0])
    datos = pd.DataFrame({"x": np.exp(valores) if usar_log else valores, "fija": 7.0})
    _establecer_perfil(icc_2016, datos)
    etapa = icc_2016.clustering
    grupos = etapa.clustering_jerarquico(2, logaritmos=["x"] if usar_log else None)
    comparado = etapa.obtener_perfil_comparado()
    assert comparado.index.get_level_values("Variable").tolist() == ["x"]
    assert comparado.columns.tolist() == sorted(grupos.unique())
    assert comparado.attrs["logaritmos"] == (("x",) if usar_log else ())
    assert comparado.iloc[0][int(grupos.iloc[0])] == pytest.approx(
        -49.5 / np.sqrt(2450.5)
    )
    assert comparado.iloc[0][int(grupos.iloc[2])] == pytest.approx(
        49.5 / np.sqrt(2450.5)
    )
    comparado.iloc[:, :] = 0.0
    assert etapa.obtener_perfil_comparado().abs().sum().sum() > 0


def test_comunas_por_grupo_incluye_todas_sin_imputar(icc_2016: ICC) -> None:
    """Devolver cada comuna observada una sola vez y listas independientes."""
    _establecer_perfil(icc_2016, pd.DataFrame({"x": [1.0, np.nan, 10.0, 11.0]}))
    etapa = icc_2016.clustering
    grupos = etapa.clustering_jerarquico(2, tipo_tratamiento="excluir_incompletos")
    comunas = etapa.obtener_comunas_por_grupo()
    assert list(comunas) == sorted(grupos.unique())
    todas = [comuna for miembros in comunas.values() for comuna in miembros]
    assert len(todas) == len(set(todas)) == len(grupos)
    assert set(todas) == {"0", "2", "3"}
    for grupo, miembros in comunas.items():
        assert miembros == grupos.index[grupos.eq(grupo)].tolist()

    comunas[next(iter(comunas))].clear()
    assert sum(map(len, etapa.obtener_comunas_por_grupo().values())) == len(grupos)


def test_consultas_y_perfil_grafico_no_reajustan(
    icc_2016: ICC, perfil: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consultar y dibujar resultados sin ajustar modelos ni cambiar decisiones."""
    etapa = icc_2016.clustering
    grupos = etapa.clustering_jerarquico(2)
    comparado = etapa.obtener_perfil_comparado()
    decisiones = deepcopy(icc_2016.hiperparametros.clustering)
    enlaces = etapa.enlaces.copy()

    def impedir_ajuste(*_args: object, **_kwargs: object) -> None:
        """Detectar cualquier ajuste posterior al cálculo de los grupos."""
        raise AssertionError("No se debe reajustar el modelo ni su escala")

    monkeypatch.setattr("src.clustering.AgglomerativeClustering.fit", impedir_ajuste)
    monkeypatch.setattr("src.clustering.StandardScaler.fit", impedir_ajuste)
    ax = etapa.graficar_perfil_comparado()
    try:
        imagen = ax.images[0].get_array()
        assert imagen is not None
        np.testing.assert_allclose(np.asarray(imagen), comparado.to_numpy())
        for texto, grupo in zip(ax.get_xticklabels(), comparado.columns, strict=True):
            assert texto.get_color() == etapa.colores_grupos[int(grupo)]

        assert sum(map(len, etapa.obtener_comunas_por_grupo().values())) == len(grupos)
        pd.testing.assert_frame_equal(etapa.obtener_perfil_comparado(), comparado)
        pd.testing.assert_frame_equal(etapa.enlaces, enlaces)
        assert etapa.grupos is not None
        pd.testing.assert_series_equal(etapa.grupos, grupos)
        assert icc_2016.hiperparametros.clustering == decisiones
    finally:
        plt.close(cast(Figure, ax.figure))


def test_consultas_requieren_ajuste_vigente(
    icc_2016: ICC, perfil: pd.DataFrame
) -> None:
    """Rechazar resultados inexistentes o invalidados por un cambio en el perfil."""
    etapa = icc_2016.clustering
    for ajustado in [False, True]:
        if ajustado:
            etapa.clustering_jerarquico(2)
            icc_2016.datos_comunas["0"]["x"] = 30.0

        with pytest.raises(RuntimeError, match="Primero ajuste"):
            etapa.obtener_perfil_comparado()
        with pytest.raises(RuntimeError, match="Primero ajuste"):
            etapa.obtener_comunas_por_grupo()
        with pytest.raises(RuntimeError, match="Primero ajuste"):
            etapa.graficar_perfil_comparado()
