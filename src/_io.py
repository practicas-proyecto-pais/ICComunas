"""Lectura y validación de las fuentes del ICC."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from ._tipos import Metadatos, TipoDatoInvalido, ValorMetadato


def leer_csv(ruta: str | Path, columnas: Sequence[str] = ()) -> pd.DataFrame:
    """
    Leer una fuente en formato largo conservando los identificadores como texto.

    Parameters
    ----------
    ruta : str or Path
        Archivo CSV con codificación UTF-8 y separador coma.
    columnas : sequence of str, default=()
        Encabezados que deben estar presentes.

    Returns
    -------
    pandas.DataFrame
        Datos originales, sin convertir ni imputar sus valores.
    """
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        encabezado = next((fila for fila in csv.reader(archivo) if fila), [])

    nombres = [columna.strip() for columna in encabezado]
    if len(nombres) != len(set(nombres)):
        raise ValueError(f"Hay encabezados duplicados en {ruta}.")

    datos = pd.read_csv(ruta, encoding="utf-8-sig", dtype="string")
    datos.columns = datos.columns.str.strip()
    validar_columnas(datos, columnas)
    return datos


def _rechazar_claves_duplicadas(pares: list[tuple[str, object]]) -> dict[str, object]:
    """Evitar que el lector JSON sobrescriba identificadores o atributos repetidos."""
    resultado: dict[str, object] = {}

    for clave, valor in pares:
        if clave in resultado:
            raise ValueError(f"Clave JSON duplicada: {clave!r}.")

        resultado[clave] = valor

    return resultado


def leer_metadatos(ruta: str | Path) -> Metadatos:
    """
    Leer metadatos organizados por identificador. Pueden ser comunas o índices de preguntas.

    Parameters
    ----------
    ruta : str or Path
        Archivo JSON con un objeto de atributos por identificador.

    Returns
    -------
    dict
        Metadatos resueltos por identificador.
    """
    with open(ruta, encoding="utf-8-sig") as archivo:
        contenido: object = json.load(
            archivo, object_pairs_hook=_rechazar_claves_duplicadas
        )

    if not isinstance(contenido, dict):
        raise TypeError(f"Se esperaba un objeto JSON en {ruta}.")

    resultado: Metadatos = {}
    for identificador, atributos in contenido.items():
        if not isinstance(atributos, dict) or not all(
            isinstance(clave, str)
            and (valor is None or isinstance(valor, (str, int, float)))
            for clave, valor in atributos.items()
        ):
            raise ValueError(f"Metadatos inválidos para {identificador!r} en {ruta}.")

        clave = str(identificador).strip()

        if not clave or clave in resultado:
            raise ValueError(f"Identificador vacío o duplicado en {ruta}.")

        resultado[clave] = cast(dict[str, ValorMetadato], atributos)

    return resultado


def validar_columnas(datos: pd.DataFrame, columnas: Sequence[str]) -> None:
    """
    Comprobar la presencia de los encabezados requeridos.

    Parameters
    ----------
    datos : pandas.DataFrame
        Tabla que se desea validar.
    columnas : sequence of str
        Encabezados obligatorios.

    Raises
    ------
    ValueError
        Si falta alguno de los encabezados.
    """
    faltantes = set(columnas).difference(datos.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {sorted(faltantes)}.")


def tratar_datos_no_validos(
    valores: pd.Series, invalidos: TipoDatoInvalido
) -> pd.Series:
    """
    Convertir los valores inválidos de una serie a NaN en caso de
    que `invalidos = "faltante"`, o tirar error en caso contrario si se encuentran
    valores inválidos.

    Parameters
    ----------
    valores : pandas.Series
        Valores originales.
    invalidos : {'error', 'faltante'}
        Rechazar texto no numérico e infinitos, o marcarlos como ausentes.

    Returns
    -------
    pandas.Series
        Valores de punto flotante con NaN para las ausencias.
    """
    if invalidos not in ("error", "faltante"):
        raise ValueError("invalidos debe ser 'error' o 'faltante'.")

    originales = valores.mask(valores.astype("string").str.fullmatch(r"\s*", na=False))
    numericos = pd.to_numeric(originales, errors="coerce").astype(float)

    # Valores cuyos valores originales existen, pero el resultado a convertir a número no es finito
    no_validos = originales.notna() & ~np.isfinite(numericos)
    if no_validos.any() and invalidos == "error":
        ejemplos = originales.loc[no_validos].head(5).tolist()
        raise ValueError(f"Valores no numéricos o no finitos: {ejemplos}.")

    # Devuelve el arreglo con los valores numéricos, rellenando con NaNs en caso contrario
    return numericos.where(np.isfinite(numericos))
