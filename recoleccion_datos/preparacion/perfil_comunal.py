"""Preparar un perfil comunal con los atributos elegidos y su procedencia publicada."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import cast

from .clasificacion import CAMPOS_BASE, Clasificaciones, texto_base


def construir_perfil(
    filas: list[dict[str, str]], datos_comunales: Clasificaciones, año: int
) -> tuple[dict[str, dict[str, str | float | None]], dict[str, object]]:
    """
    Reunir atributos por comuna y conservar como nulos los valores contradictorios.

    Parameters
    ----------
    filas : list of dict
        Observaciones anuales homologadas de la matriz completa.
    datos_comunales : dict
        Sección validada del registro que relaciona cada fuente:indicador con
        su Nombre y sus antecedentes de clasificación.
    año : int
        Año del estudio, conservado en la procedencia del perfil.

    Returns
    -------
    dict of str to dict
        Código y atributos numéricos por comuna. Las ausencias y los valores
        contradictorios se conservan como None.
    dict
        Año, selección y registros originales de procedencia por atributo.
    """
    seleccion = {
        clave: cast(str, ficha["Nombre"]) for clave, ficha in datos_comunales.items()
    }
    territorios: dict[str, str | None] = {}
    valores: dict[tuple[str, str], set[float]] = defaultdict(set)
    fuentes: dict[str, dict[str, list[dict[str, str | None]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for fila in filas:
        nombre = fila["Comuna homologada"]
        codigo = fila["CUT homologado"]
        if codigo == "NaN":
            nombre = fila["Unidad Territorial"]
            territorios.setdefault(nombre, None)
        else:
            territorios[nombre] = codigo

        atributo = seleccion.get(fila["ID Clasificación"])
        if not atributo:
            continue

        if fila["Valor"] != "NaN":
            valores[nombre, atributo].add(float(fila["Valor"]))

        fuentes[nombre][atributo].append(
            {
                "Nombre": atributo,
                **{campo: texto_base(fila.get(campo)) for campo in CAMPOS_BASE},
                "Descripción": cast(
                    str,
                    datos_comunales[fila["ID Clasificación"]].get("Descripción")
                    or fila.get("Descripción", "NaN"),
                ),
                **{
                    campo: fila[campo]
                    for campo in (
                        "Fuente",
                        "URL Fuente",
                        "URL Institución",
                        "Periodo",
                        "Año",
                        "ID Indicador",
                        "Unidad",
                    )
                },
            }
        )

    datos = {}
    for nombre, codigo_perfil in sorted(territorios.items()):
        ficha: dict[str, str | float | None] = {"Codigo": codigo_perfil}
        for atributo in seleccion.values():
            candidatos = valores[nombre, atributo]
            ficha[atributo] = next(iter(candidatos)) if len(candidatos) == 1 else None
            if len(candidatos) > 1:
                logging.getLogger(__name__).warning(
                    "Valores contradictorios de %s para %s", atributo, nombre
                )

        datos[nombre] = ficha

    return datos, {"año": año, "seleccion": seleccion, "comunas": fuentes}
