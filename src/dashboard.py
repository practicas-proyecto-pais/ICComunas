"""Consulta comunal de resultados calculados para apoyar el diagnóstico territorial."""

from copy import deepcopy
from typing import TYPE_CHECKING, NotRequired, TypedDict

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from .icc import ICC


class DashboardComuna(TypedDict):
    """Tablas independientes y figura opcional de la consulta comunal."""

    resumen: pd.Series
    indice_global: pd.DataFrame
    indices_subsistemas: pd.DataFrame
    indices_categorias: pd.DataFrame
    indices: pd.DataFrame
    variables: pd.DataFrame
    datos_comunales: pd.Series
    figura: NotRequired[Figure]


def _consultar_indices(estudio: "ICC", comuna: str) -> pd.DataFrame:
    """Consultar los puntajes, posiciones, medias y coberturas de cada nivel."""
    indice = estudio.indices.global_competitividad
    ranking = estudio.indices.ranking
    if indice is None or ranking is None:
        raise RuntimeError("Primero calcule el índice global del ICC.")

    if comuna not in indice.index:
        raise KeyError(f"La comuna {comuna!r} no pertenece al índice calculado.")

    filas = []
    etiquetas = []
    for nivel, tabla, cobertura in [
        (
            "Global",
            indice.to_frame("ICC"),
            estudio.indices.cobertura_global.to_frame("ICC"),
        ),
        (
            "Subsistema",
            estudio.indices.por_subsistema,
            estudio.indices.cobertura_por_subsistema,
        ),
        (
            "Categoría",
            estudio.indices.por_categoria,
            estudio.indices.cobertura_por_categoria,
        ),
    ]:
        if tabla is None:
            continue

        posiciones = tabla.rank(ascending=False, method="average")
        for columna in tabla.columns:
            etiquetas.append(
                (nivel, *columna)
                if isinstance(columna, tuple)
                else (nivel, columna if nivel == "Subsistema" else "", "")
            )
            filas.append(
                {
                    "Puntaje": tabla.at[comuna, columna],
                    "Posición": ranking.at[comuna]
                    if nivel == "Global"
                    else posiciones.at[comuna, columna],
                    "Comunas con dato": int(tabla[columna].notna().sum()),
                    "Media comunal": tabla[columna].mean(),
                    "Cobertura": cobertura.at[comuna, columna],
                }
            )

    return pd.DataFrame(
        filas,
        index=pd.MultiIndex.from_tuples(
            etiquetas, names=["Nivel", "Subsistema", "Categoría"]
        ),
    )


def _separar_indices(
    indices: pd.DataFrame, comuna: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separar los tres niveles conservando sus nombres e independencia."""
    niveles = indices.index.get_level_values("Nivel")
    global_comuna = indices.loc[niveles == "Global"].copy(deep=True)
    global_comuna.index = pd.Index([comuna], name="Comuna")

    subsistemas = (
        indices.loc[niveles == "Subsistema"]
        .droplevel(["Nivel", "Categoría"])
        .copy(deep=True)
    )
    categorias = indices.loc[niveles == "Categoría"].droplevel("Nivel").copy(deep=True)
    return global_comuna, subsistemas, categorias


def _consultar_variables(estudio: "ICC", comuna: str) -> pd.DataFrame:
    """Consultar valores, puntajes y pesos de los indicadores disponibles."""
    matriz = estudio.matriz.matriz_completa
    normalizada = estudio.matriz.matriz_completa_normalizada
    if matriz is None or normalizada is None:
        raise RuntimeError("Se requieren las matrices del estudio calculado.")

    utilizadas = estudio.ejecucion.matriz_indices
    if utilizadas is None:
        utilizadas = estudio.reduccion.matriz_seleccionada

    if utilizadas is None:
        utilizadas = normalizada

    columnas = matriz.columns.union(utilizadas.columns, sort=False)
    variables = estudio.matriz.atributos.reindex(columnas).copy(deep=True)
    variables["Valor original"] = matriz.reindex(index=[comuna], columns=columnas).iloc[
        0
    ]
    variables["Puntaje normalizado"] = normalizada.reindex(
        index=[comuna], columns=columnas
    ).iloc[0]
    variables["Puntaje utilizado"] = utilizadas.reindex(
        index=[comuna], columns=columnas
    ).iloc[0]
    variables["Utilizada en el índice"] = (
        estudio.indices.pesos_variables.reindex(columnas).fillna(0).gt(0)
    )
    variables["Peso registrado"] = estudio.indices.pesos_variables.reindex(columnas)
    return variables


def _graficar_categorias(categorias: pd.DataFrame, comuna: str) -> Figure:
    """Comparar los puntajes de categoría con sus medias comunales observadas."""
    fig, ax = plt.subplots(
        figsize=(10, max(4, len(categorias) * 0.34)), layout="constrained"
    )
    tabla = categorias[["Puntaje", "Media comunal"]].copy()
    tabla.index = [f"{s} · {c}" for s, c in tabla.index]
    tabla.plot.barh(ax=ax)
    for fila, puntaje in enumerate(tabla["Puntaje"]):
        if pd.isna(puntaje):
            ax.text(1, fila - 0.12, "Sin dato", fontsize=8)

    ax.set_xlim(0, 100)
    ax.set_xlabel("Puntaje orientado [0, 100]")
    ax.set_ylabel("")
    ax.set_title(comuna)
    ax.invert_yaxis()
    return fig


def dashboard_comuna(
    estudio: "ICC", comuna: str, *, graficar: bool = False
) -> DashboardComuna:
    """Reunir resultados existentes de una comuna sin ajustar ni recalcular el estudio."""
    indices = _consultar_indices(estudio, comuna)
    global_comuna, subsistemas, categorias = _separar_indices(indices, comuna)
    fila_global = global_comuna.iloc[0]

    resultado: DashboardComuna = {
        "resumen": pd.Series(
            {
                "Comuna": comuna,
                "ICC": fila_global["Puntaje"],
                "Posición": fila_global["Posición"],
                "Comunas con ICC": int(fila_global["Comunas con dato"]),
            }
        ),
        "indice_global": global_comuna,
        "indices_subsistemas": subsistemas,
        "indices_categorias": categorias,
        "indices": indices,
        "variables": _consultar_variables(estudio, comuna),
        "datos_comunales": pd.Series(
            deepcopy(estudio.datos_comunas.get(comuna, {})), dtype=object
        ),
    }
    if graficar and not categorias.empty:
        resultado["figura"] = _graficar_categorias(categorias, comuna)

    return resultado
