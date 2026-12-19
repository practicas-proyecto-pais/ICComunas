"""Cruce territorial y paneles cartográficos compartidos por ICC y clustering."""

from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from ._tipos import Metadatos


def cargar_cartografia() -> gpd.GeoDataFrame:
    """Leer la capa comunal compartida del Censo 2024 desde el repositorio."""
    ruta = (
        Path(__file__).resolve().parents[1]
        / "data/cartografia/comunas_censo_2024.geojson"
    )
    return gpd.read_file(ruta)


def normalizar_cut(codigos: pd.Series) -> pd.Series:
    """Validar códigos enteros y representarlos con cinco dígitos."""
    numeros = pd.to_numeric(codigos, errors="coerce")
    if (
        numeros.isna().any()
        or numeros.mod(1).ne(0).any()
        or not numeros.between(1, 99999).all()
    ):
        raise ValueError(
            "Los códigos CUT deben ser enteros válidos de hasta cinco dígitos."
        )

    return numeros.astype("int64").astype("string").str.zfill(5)


def preparar_mapa(
    cartografia: gpd.GeoDataFrame | None,
    comunas: pd.Index,
    datos_comunas: Metadatos,
    valores: pd.Series,
    columna_valor: str,
    columna_codigo: str = "CUT",
) -> gpd.GeoDataFrame:
    """Unir valores existentes y polígonos por CUT, conservando las comunas sin dato."""
    if cartografia is None:
        cartografia = cargar_cartografia()

    metadatos = pd.DataFrame.from_dict(datos_comunas, orient="index")
    metadatos = metadatos.reindex(comunas)

    if "Codigo" not in metadatos or columna_codigo not in cartografia:
        raise ValueError(
            "Se requieren códigos CUT en los datos comunales y la cartografía."
        )

    if cartografia.crs is None:
        raise ValueError("La cartografía debe declarar su sistema de coordenadas.")

    codigos = normalizar_cut(metadatos["Codigo"])
    mapa = cartografia[[columna_codigo, cartografia.geometry.name]].copy()
    mapa["CUT"] = normalizar_cut(mapa[columna_codigo])

    if codigos.duplicated().any() or mapa["CUT"].duplicated().any():
        raise ValueError("Los códigos CUT deben ser únicos por comuna.")

    ausentes = sorted(set(codigos).difference(mapa["CUT"]))
    if ausentes:
        raise ValueError(f"Faltan polígonos para las comunas con CUT: {ausentes}.")

    mapa = mapa.loc[mapa["CUT"].isin(codigos)].copy()
    if (
        mapa.geometry.isna().any()
        or mapa.geometry.is_empty.any()
        or not mapa.geometry.is_valid.all()
        or not mapa.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    ):
        raise ValueError("Se requieren polígonos comunales válidos y no vacíos.")

    valores_por_cut = pd.Series(valores.to_numpy(), index=codigos.loc[valores.index])
    mapa[columna_valor] = mapa["CUT"].map(valores_por_cut)
    return mapa.to_crs(4326)


def _dibujar_panel(
    mapa: gpd.GeoDataFrame,
    ax: Axes,
    limites: tuple[float, float, float, float],
) -> None:
    """Recortar los polígonos para dibujarlos sin modificar su asignación de grupo."""
    vista = mapa.clip(limites)
    if not vista.empty:
        vista.plot(ax=ax, color=vista["Color"], edgecolor="#606060", linewidth=0.25)

    ax.set_xlim(limites[0], limites[2])
    ax.set_ylim(limites[1], limites[3])
    ax.set_axis_off()


def dibujar_mapa(
    mapa: gpd.GeoDataFrame, colores: pd.Series, axes: Sequence[Axes] | None = None
) -> tuple[Axes, Axes, Axes]:
    """Dibujar norte, centro, sur e islas a partir de colores ya definidos por comuna."""
    mapa = mapa.copy()
    mapa["Color"] = colores.to_numpy()
    if axes is None:
        _, creados = plt.subplots(1, 3, figsize=(12, 10), dpi=150, layout="constrained")
        ejes = list(creados)
    else:
        ejes = list(axes)
        if len(ejes) != 3 or any(e.figure is not ejes[0].figure for e in ejes):
            raise ValueError("Se requieren tres ejes de una misma figura.")

    paneles = [
        ("Norte", (-74.0, -32.0, -66.7, -17.0)),
        ("Centro", (-74.9, -41.5, -69.4, -32.0)),
        ("Sur", (-76.5, -56.5, -66.0, -41.5)),
    ]

    for ax, (titulo, limites) in zip(ejes, paneles, strict=True):
        _dibujar_panel(mapa, ax, limites)
        ax.set_title(titulo)

    islas = [
        ("05201", "Rapa Nui", (-109.5, -27.25, -109.2, -27.0)),
        ("05104", "Juan Fernández", (-80.95, -33.92, -78.65, -33.5)),
    ]

    posiciones = [(0.01, 0.04, 0.28, 0.20), (0.02, 0.65, 0.33, 0.20)]

    for ax, (codigo, titulo, limites), posicion in zip(ejes, islas, posiciones):
        if mapa["CUT"].eq(codigo).any():
            recuadro = ax.inset_axes(posicion)

            _dibujar_panel(mapa.loc[mapa["CUT"].eq(codigo)], recuadro, limites)

            recuadro.set_title(titulo, fontsize=9)
            recuadro.set_axis_on()
            recuadro.set_xticks([])
            recuadro.set_yticks([])
            recuadro.set_xlabel("")
            recuadro.set_ylabel("")

            for borde in recuadro.spines.values():
                borde.set_color("#aaaaaa")
                borde.set_linewidth(0.6)

    return ejes[0], ejes[1], ejes[2]
