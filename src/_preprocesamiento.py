"""Preparación común de las matrices utilizadas por el pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._constantes import NIVELES_VARIABLE, TOLERANCIA_NUMERICA
from ._tipos import TipoTratamientoFaltantes

if TYPE_CHECKING:
    from .icc import ICC


def preparar_matriz(
    matriz: pd.DataFrame, *, permitir_nan: bool = False
) -> pd.DataFrame:
    """
    Validar identificadores y convertir una matriz numérica.

    Parameters
    ----------
    matriz : pandas.DataFrame
        Observaciones por filas y características por columnas.
    permitir_nan : bool, default=False
        Conservar ausencias para que otra etapa aplique su política explícita.

    Returns
    -------
    pandas.DataFrame
        Copia numérica con índices únicos, sin infinitos ni dimensiones vacías.
    """
    if matriz.empty:
        raise ValueError("La matriz debe contener observaciones y variables.")

    if matriz.index.has_duplicates or matriz.columns.has_duplicates:
        raise ValueError("Los identificadores de filas y columnas deben ser únicos.")

    resultado = matriz.astype(float)

    valores = resultado.to_numpy(dtype=float)
    if np.isinf(valores).any():
        raise ValueError("La matriz contiene valores infinitos.")

    if not permitir_nan and np.isnan(valores).any():
        raise ValueError("La matriz contiene ausencias; defina su tratamiento.")

    return resultado


def obtener_matriz(padre: ICC, matriz: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Obtener los puntajes seleccionados o la matriz normalizada disponible.

    Parameters
    ----------
    padre : ICC
        Estudio que contiene las matrices.
    matriz : pandas.DataFrame, optional
        Puntajes alternativos, con los mismos cuatro niveles de identificadores.

    Returns
    -------
    pandas.DataFrame
        Copia numérica con valores observados en [0, 100].
    """
    if matriz is None:
        matriz = padre.reduccion.matriz_seleccionada
        if matriz is None:
            matriz = padre.matriz.matriz_completa_normalizada

    if matriz is None:
        raise RuntimeError("Primero construya y normalice la matriz de datos.")

    if (
        not isinstance(matriz.columns, pd.MultiIndex)
        or list(matriz.columns.names) != NIVELES_VARIABLE
    ):
        raise ValueError(
            "Se requieren columnas (Subsistema, Fuente, Variable, Sentido)."
        )

    resultado = preparar_matriz(matriz, permitir_nan=True)
    observados = resultado.to_numpy(dtype=float)

    # Admite que los valores esten ligeramente fuera de [0, 100] bajo cierta tolerancia
    if (
        (observados < -TOLERANCIA_NUMERICA) | (observados > 100 + TOLERANCIA_NUMERICA)
    ).any():
        raise ValueError("Los puntajes normalizados deben estar entre 0 y 100.")

    return resultado.clip(0, 100)


def tratar_faltantes(
    matriz: pd.DataFrame, tipo_tratamiento: TipoTratamientoFaltantes
) -> pd.DataFrame:
    """
    Seleccionar observaciones completas o exigir datos sin ausencias.

    Parameters
    ----------
    matriz : pandas.DataFrame
        Matriz numérica de entrada.
    tipo_tratamiento : {'exigir_completos', 'excluir_incompletos'}
        Rechazar ausencias o excluir filas incompletas.

    Returns
    -------
    pandas.DataFrame
        Matriz apta para un ajuste con al menos dos observaciones.
    """
    if tipo_tratamiento not in ("exigir_completos", "excluir_incompletos"):
        raise ValueError(
            "tipo_tratamiento debe ser 'exigir_completos' o 'excluir_incompletos'."
        )

    resultado = (
        matriz.dropna() if tipo_tratamiento == "excluir_incompletos" else matriz.copy()
    )

    if resultado.isna().any().any():
        raise ValueError(
            "Hay datos ausentes; use "
            "tipo_tratamiento='excluir_incompletos' para excluir filas."
        )

    if len(resultado) < 2:
        raise ValueError("Se requieren al menos dos observaciones completas.")

    return resultado


def estandarizar_matriz(
    matriz: pd.DataFrame, *, excluir_constantes: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Centrar y escalar con la desviación estándar muestral.

    Parameters
    ----------
    matriz : pandas.DataFrame
        Matriz completa con al menos dos observaciones.
    excluir_constantes : bool, default=False
        Excluir columnas constantes; en caso contrario se rechazan.

    Returns
    -------
    tuple
        Matriz estandarizada, medias y desviaciones de las columnas conservadas.
    """
    medias = matriz.mean()
    desviaciones = matriz.std(ddof=1)

    constantes = desviaciones.eq(0) | ~np.isfinite(desviaciones)
    if constantes.any() and not excluir_constantes:
        raise ValueError(
            f"Variables sin variación en el ajuste: {list(matriz.columns[constantes])}."
        )

    columnas = matriz.columns[~constantes]
    if len(columnas) == 0:
        raise ValueError("No quedan características con variación.")

    medias, desviaciones = medias.loc[columnas], desviaciones.loc[columnas]

    return matriz.loc[:, columnas].sub(medias).div(desviaciones), medias, desviaciones
