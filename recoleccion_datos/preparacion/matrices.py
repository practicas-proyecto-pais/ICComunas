"""Exportar las observaciones completas y su entrada en formato largo para el ICC."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from ..infraestructura.observaciones import COLUMNAS
from .clasificacion import CAMPOS_BASE, CAMPOS_INTERNOS, Clasificaciones, texto_base
from .territorios import COLUMNAS_TERRITORIALES

TERRITORIO = (
    "Unidad Territorial",
    "Código CUT",
    "Nivel Territorial",
    *COLUMNAS_TERRITORIALES,
)
COLUMNAS_COMPLETA = (
    *TERRITORIO,
    *(campo for campo in COLUMNAS if campo not in (*TERRITORIO, *CAMPOS_INTERNOS)),
    "ID Clasificación",
    "Conjunto de datos",
)
COLUMNAS_ICC = (
    "Unidad Territorial",
    "Variable",
    "Subsistema",
    "Valor",
    "Sentido",
    "Categoría",
    "Descripción",
    "ID Clasificación",
    "Nombre publicado",
    *CAMPOS_BASE,
    "Unidad",
    "Periodo",
    "Fuente",
    "URL Fuente",
    "URL Institución",
)


def _asignar_nombres(filas: list[dict[str, str]]) -> None:
    """Distinguir indicadores homónimos mediante su unidad y, si hace falta, su fuente."""
    indicadores = {fila["ID Clasificación"]: fila for fila in filas}
    nombres = {identidad: fila["Variable"] for identidad, fila in indicadores.items()}
    for campo in ("Unidad", "Fuente"):
        repeticiones = Counter(
            (fila["Subsistema"], nombres[identidad])
            for identidad, fila in indicadores.items()
        )
        for identidad, fila in indicadores.items():
            if repeticiones[fila["Subsistema"], nombres[identidad]] > 1 and fila[
                campo
            ] not in ("", "NaN"):
                nombres[identidad] = f"{nombres[identidad]} ({fila[campo]})"

    claves: dict[tuple[str, str], str] = {}
    for identidad, fila in indicadores.items():
        clave = fila["Subsistema"], nombres[identidad]
        if clave in claves:
            raise ValueError(
                "Defina nombres distintos en Nombre del registro para "
                f"{claves[clave]} y {identidad}: {clave[1]!r}."
            )

        claves[clave] = identidad

    for fila in filas:
        fila["Variable"] = nombres[fila["ID Clasificación"]]


def _motivos_exclusion(fila: dict[str, str]) -> tuple[str, ...]:
    """Identificar calidad insuficiente y metadatos pendientes que impiden usar el ICC."""
    motivos = []
    if fila.get("Estado") == "no_fiable":
        motivos.append("estimacion_no_fiable")

    for campo, motivo in (
        ("Subsistema", "sin_subsistema"),
        ("Categoría", "sin_categoria"),
    ):
        if fila[campo] == "NaN" or not fila[campo].strip():
            motivos.append(motivo)

    if fila["Sentido"] not in ("positivo", "negativo"):
        motivos.append("sin_sentido_positivo_o_negativo")

    if fila["CUT homologado"] == "NaN" or fila["Comuna homologada"] == "NaN":
        motivos.append("sin_comuna_homologada")

    return tuple(motivos)


def _adaptar_fila_icc(
    fila: dict[str, str], clasificaciones: Clasificaciones
) -> dict[str, str]:
    """Separar los textos revisados, el rótulo del recolector y los textos de origen."""
    adaptada = {
        campo: fila[campo]
        for campo in COLUMNAS_ICC
        if campo
        not in ("Unidad Territorial", "Variable", "Nombre publicado", *CAMPOS_BASE)
    }
    ficha = clasificaciones.get(fila["ID Clasificación"], {})
    nombre = ficha.get("Nombre")
    if not isinstance(nombre, str) or not nombre.strip():
        nombre = (
            fila["Nombre ICC"]
            if fila["Nombre ICC"] not in ("", "NaN")
            else fila["Variable"]
        )

    descripcion = ficha.get("Descripción")
    if isinstance(descripcion, str) and descripcion.strip():
        adaptada["Descripción"] = descripcion

    adaptada.update(
        {
            "Unidad Territorial": fila["Comuna homologada"],
            "Variable": nombre,
            "Nombre publicado": fila["Variable"],
            **{campo: texto_base(fila.get(campo)) or "NaN" for campo in CAMPOS_BASE},
        }
    )
    return adaptada


def construir_matriz_icc(
    filas: list[dict[str, str]],
    *,
    clasificaciones: Clasificaciones | None = None,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """
    Preparar la fuente externa del ICC y registrar las observaciones excluidas.

    Parameters
    ----------
    filas : list of dict
        Observaciones de la matriz completa, ya clasificadas y homologadas.
    clasificaciones : dict, optional
        Registro por fuente:indicador. La descripción del registro tiene
        prioridad sobre la de la fuente cuando contiene texto.

    Returns
    -------
    list of dict
        Observaciones compatibles con datos_externos del ICC.
    dict
        Cantidades, criterio y exclusiones por indicador para configuracion.json.

    Notes
    -----
    Se exige clasificación completa, sentido positivo o negativo y comuna
    homologada. Las estimaciones con estado no_fiable quedan fuera de esta
    entrada y se conservan en la matriz completa. Para la columna Variable se
    usa Nombre del registro. Si falta, se usa Nombre ICC de la observación
    y, en su defecto, el rótulo del recolector. Para distinguir
    nombres repetidos en un subsistema se añade la unidad y, si hace falta,
    la fuente.

    ID Clasificación conserva la clave fuente:indicador. Se conservan NaN,
    períodos y fuentes. Los duplicados por comuna e indicador
    y los indicadores con metadatos contradictorios quedan en la matriz completa.
    """
    indicadores: dict[str, list[dict[str, str]]] = defaultdict(list)
    exclusiones: Counter[tuple[str, tuple[str, ...]]] = Counter()
    for fila in filas:
        identidad = fila["ID Clasificación"]
        motivos = _motivos_exclusion(fila)
        if motivos:
            exclusiones[identidad, motivos] += 1
            continue

        adaptada = _adaptar_fila_icc(fila, clasificaciones or {})
        indicadores[identidad].append(adaptada)

    resultado = []
    atributos = tuple(
        c for c in COLUMNAS_ICC if c not in ("Unidad Territorial", "Valor")
    )
    for identidad, observaciones in indicadores.items():
        comunas = Counter(fila["Unidad Territorial"] for fila in observaciones)
        unicas = []
        for fila in observaciones:
            if comunas[fila["Unidad Territorial"]] > 1:
                exclusiones[identidad, ("observaciones_repetidas",)] += 1
            else:
                unicas.append(fila)

        # La API requiere una ficha por indicador. La matriz completa conserva
        # los originales si hay variantes o faltan textos en algunas comunas
        for campo in CAMPOS_BASE:
            textos = {fila[campo] for fila in unicas if fila[campo] != "NaN"}
            texto = next(iter(textos)) if len(textos) == 1 else "NaN"
            for fila in unicas:
                fila[campo] = texto

        metadatos = {tuple(fila[campo] for campo in atributos) for fila in unicas}
        if len(metadatos) > 1:
            exclusiones[identidad, ("metadatos_inconsistentes",)] += len(unicas)
        else:
            resultado.extend(unicas)

    _asignar_nombres(resultado)
    resumen = {
        "archivo": "matriz_icc.csv",
        "observaciones": len(resultado),
        "variables": len({fila["ID Clasificación"] for fila in resultado}),
        "comunas": len({fila["Unidad Territorial"] for fila in resultado}),
        "criterio": (
            "Clasificación completa, sentido positivo o negativo y comuna homologada. "
            "Sin agregación ni imputación. "
            "Se excluyen duplicados por comuna e indicador y metadatos inconsistentes."
            " Las estimaciones con estado no_fiable se conservan solo en la matriz completa."
        ),
        "nombres_variables": (
            "Nombre del registro cuando existe, o Nombre ICC y nombre publicado como alternativas. "
            "Los homónimos dentro de un subsistema se distinguen por unidad y fuente. "
            "La clave fuente:indicador se conserva en ID Clasificación."
        ),
        "exclusiones": [
            {"variable": identidad, "motivos": list(motivos), "observaciones": cantidad}
            for (identidad, motivos), cantidad in sorted(exclusiones.items())
        ],
    }
    return resultado, resumen


def guardar_matrices(
    directorio: Path,
    completas: list[dict[str, str]],
    icc: list[dict[str, str]],
) -> None:
    """
    Guardar ambas matrices sin alterar los valores ni agregar observaciones.

    Parameters
    ----------
    directorio : pathlib.Path
        Directorio existente donde escribir matriz_completa.csv y matriz_icc.csv.
    completas, icc : list of dict
        Observaciones originales y observaciones adaptadas al ICC, respectivamente.
    """
    for nombre, columnas, filas in (
        ("matriz_completa.csv", COLUMNAS_COMPLETA, completas),
        ("matriz_icc.csv", COLUMNAS_ICC, icc),
    ):
        with (directorio / nombre).open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, columnas)
            escritor.writeheader()
            escritor.writerows(
                {k: v for k, v in fila.items() if k not in CAMPOS_INTERNOS}
                for fila in filas
            )
