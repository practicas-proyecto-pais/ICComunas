"""Verificar la unión por CUT, las ausencias y la representación de grupos en el mapa."""

from copy import deepcopy
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from shapely.geometry import box

from src import ICC, Variable, mapas
from src._constantes import NIVELES_VARIABLE
from src._tipos import ValorMetadato

# isort: split


CUT = {"A": "01101", "B": "01107", "C": "13101", "D": "13102"}


def _colores_por_cut(
    axes: tuple[Axes, Axes, Axes], cartografia: gpd.GeoDataFrame
) -> dict[str, str]:
    """Identificar cada polígono dibujado por un punto interior de su comuna."""
    comunas = cartografia.to_crs(4326).set_index("CUT")
    colores = {}
    for codigo, geometria in comunas.geometry.items():
        punto = geometria.representative_point()
        coincidencias = [
            to_hex(np.asarray(coleccion.get_facecolor())[i])
            for ax in axes
            for coleccion in ax.collections
            for i, ruta in enumerate(coleccion.get_paths())
            if ruta.contains_point((punto.x, punto.y))
        ]
        assert len(coincidencias) == 1, codigo
        colores[str(codigo).zfill(5)] = coincidencias[0]

    return colores


def _color_leyenda(fig: Figure, etiqueta: str) -> str:
    """Obtener el color que la leyenda asigna a una etiqueta."""
    (leyenda,) = fig.findobj(match=Legend)
    (color,) = (
        to_hex(parche.get_facecolor())
        for texto, parche in zip(
            leyenda.get_texts(), leyenda.get_patches(), strict=True
        )
        if texto.get_text() == etiqueta
    )
    return color


@pytest.mark.parametrize("etapa", ["icc", "clustering"])
def test_mapa_carga_cartografia_y_crea_ejes_internamente(
    estudio_mapa: tuple[ICC, gpd.GeoDataFrame],
    monkeypatch: pytest.MonkeyPatch,
    etapa: str,
) -> None:
    """Usar la misma capa y crear los tres paneles al llamar sin argumentos."""
    icc, cartografia = estudio_mapa
    llamadas = []

    def cargar() -> gpd.GeoDataFrame:
        """Entregar la capa controlada y registrar su carga compartida."""
        llamadas.append(True)
        return cartografia

    monkeypatch.setattr(mapas, "cargar_cartografia", cargar)
    icc.indices.global_competitividad = pd.Series(
        [10.0, 20.0, float("nan"), 30.0], index=["A", "B", "C", "D"]
    )
    axes = icc.graficar_mapa() if etapa == "icc" else icc.clustering.graficar_mapa()
    try:
        assert len(axes) == 3 and llamadas == [True]
        assert [ax.get_title() for ax in axes] == ["Norte", "Centro", "Sur"]
    finally:
        plt.close(cast(Figure, axes[0].figure))


def test_mapa_icc_reutiliza_cut_y_conserva_ranking(
    estudio_mapa: tuple[ICC, gpd.GeoDataFrame],
) -> None:
    """Distinguir posiciones, empates y ausencias sin cambiar el clustering existente."""
    icc, cartografia = estudio_mapa
    assert icc.clustering.grupos is not None
    grupos = icc.clustering.grupos.copy()
    matriz = icc.matriz.matriz_completa
    assert matriz is not None
    matriz.iloc[:, 0] = [10.0, 30.0, float("nan"), 30.0]
    icc.matriz.normalizar_matriz()
    indice = icc.indices.calcular()
    decisiones = icc.hiperparametros.copiar()
    esperado = indice.rank(ascending=False, method="average")
    assert esperado.loc["B"] == esperado.loc["D"] == 1.5
    axes = icc.graficar_mapa(cartografia)
    try:
        assert [ax.get_title() for ax in axes] == ["Norte", "Centro", "Sur"]
        fig = cast(Figure, axes[0].figure)
        (escala,) = fig.findobj(match=QuadMesh)
        colores = _colores_por_cut(axes, cartografia)
        sin_indice = _color_leyenda(fig, "Sin índice (n=1)")
        assert colores[CUT["C"]] == sin_indice
        assert colores[CUT["B"]] == colores[CUT["D"]]
        assert len(set(colores.values())) == 3

        posiciones = esperado.dropna()
        paleta = escala.to_rgba(posiciones.to_numpy())
        for comuna, color in zip(posiciones.index, paleta, strict=True):
            assert colores[CUT[comuna]] == to_hex(color)

        assert icc.indices.ranking is not None
        pd.testing.assert_series_equal(icc.indices.ranking, esperado.rename("Ranking"))
        assert icc.clustering.grupos is not None
        pd.testing.assert_series_equal(icc.clustering.grupos, grupos)
        assert icc.hiperparametros == decisiones
    finally:
        plt.close(cast(Figure, axes[0].figure))


@pytest.fixture
def estudio_mapa(icc_2016: ICC) -> tuple[ICC, gpd.GeoDataFrame]:
    """Preparar cuatro comunas con CUT y una excluida por perfil incompleto."""
    datos = pd.DataFrame(
        {"x": [0.0, 1.0, 10.0, np.nan], "Codigo": list(CUT.values())},
        index=list(CUT),
    )
    icc_2016.datos_comunas = cast(
        dict[str, dict[str, ValorMetadato]], datos.to_dict(orient="index")
    )
    columnas = pd.MultiIndex.from_tuples(
        [Variable("Prueba", "Externa", "ICC", "positivo", "Prueba").como_tupla()],
        names=NIVELES_VARIABLE,
    )
    icc_2016.matriz.matriz_completa = pd.DataFrame(
        0.0, index=datos.index, columns=columnas
    )
    icc_2016.clustering.clustering_jerarquico(2, tipo_tratamiento="excluir_incompletos")
    cartografia = gpd.GeoDataFrame(
        {"CUT": [13102, 1107, 13101, 1101], "COMUNA": ["Otro nombre"] * 4},
        geometry=[
            box(-71.0, -34.0, -70.8, -33.8),
            box(-71.0, -22.0, -70.8, -21.8),
            box(-71.0, -33.0, -70.8, -32.8),
            box(-71.0, -21.0, -70.8, -20.8),
        ],
        crs=4326,
    )
    return icc_2016, cartografia


@pytest.mark.parametrize("crs", [4326, 3857])
def test_mapa_usa_cut_y_conserva_ajuste(
    estudio_mapa: tuple[ICC, gpd.GeoDataFrame],
    crs: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Colorear por CUT aunque cambien el orden, los nombres y la proyección."""
    icc, cartografia = estudio_mapa
    cartografia = cartografia.to_crs(crs)
    original = cartografia.copy(deep=True)
    grupos = icc.clustering.grupos
    assert grupos is not None
    enlaces = icc.clustering.enlaces.copy()
    decisiones = icc.hiperparametros.copiar()
    datos = deepcopy(icc.datos_comunas)

    def impedir_ajuste(*_args: object, **_kwargs: object) -> None:
        """Detectar cualquier reajuste al dibujar el mapa."""
        raise AssertionError("El mapa no debe ajustar el clustering")

    monkeypatch.setattr("src.clustering.AgglomerativeClustering.fit", impedir_ajuste)
    monkeypatch.setattr("src.clustering.StandardScaler.fit", impedir_ajuste)
    axes = icc.clustering.graficar_mapa(cartografia)
    try:
        assert [ax.get_title() for ax in axes] == ["Norte", "Centro", "Sur"]
        assert not axes[2].collections
        fig = cast(Figure, axes[0].figure)
        colores = _colores_por_cut(axes, cartografia)
        sin_grupo = _color_leyenda(fig, "Sin grupo (n=1)")
        assert colores[CUT["D"]] == sin_grupo
        assert sin_grupo not in icc.clustering.colores_grupos.values()

        for comuna, grupo in grupos.items():
            assert (
                colores[CUT[str(comuna)]] == icc.clustering.colores_grupos[int(grupo)]
            )

        assert icc.clustering.grupos is not None
        assert grupos is not None
        pd.testing.assert_series_equal(icc.clustering.grupos, grupos)
        pd.testing.assert_frame_equal(icc.clustering.enlaces, enlaces)
        assert icc.hiperparametros == decisiones
        assert icc.datos_comunas == datos
        assert_geodataframe_equal(cartografia, original)
    finally:
        plt.close(cast(Figure, axes[0].figure))


@pytest.mark.parametrize(
    "caso", ["sin_crs", "sin_comuna", "duplicado", "sin_geometria", "codigo_invalido"]
)
def test_rechazar_cartografia_ambigua_o_incompleta(
    estudio_mapa: tuple[ICC, gpd.GeoDataFrame], caso: str
) -> None:
    """Rechazar cartografía insuficiente sin cambiar las asignaciones existentes."""
    icc, cartografia = estudio_mapa
    grupos = icc.clustering.grupos
    if caso == "sin_crs":
        # GeoPandas admite retirar el CRS, sus stubs todavía exigen uno no nulo
        cartografia = cartografia.set_crs(None, allow_override=True)  # type: ignore[arg-type]
    elif caso == "sin_comuna":
        cartografia = cartografia.iloc[1:].copy()
    elif caso == "duplicado":
        cartografia.at[0, "CUT"] = cartografia["CUT"].at[1]
    elif caso == "sin_geometria":
        cartografia.loc[0, "geometry"] = None
    else:
        cartografia = cartografia.astype({"CUT": "str"})
        cartografia.loc[0, "CUT"] = "desconocido"

    with pytest.raises(ValueError):
        icc.clustering.graficar_mapa(cartografia)
    assert icc.clustering.grupos is not None
    assert grupos is not None
    pd.testing.assert_series_equal(icc.clustering.grupos, grupos)


def test_mapa_requiere_ajuste(icc_2016: ICC) -> None:
    """Exigir grupos calculados antes de consultar una cartografía."""
    with pytest.raises(RuntimeError, match="Primero ajuste"):
        icc_2016.clustering.graficar_mapa(gpd.GeoDataFrame())
