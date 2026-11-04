"""Convertir el JSON comunal del Observatorio Público a un CSV en formato largo."""

from __future__ import annotations

import csv
import json
import logging
import math
import tempfile
from pathlib import Path
from typing import cast

type ObjetoJSON = dict[str, object]
type CeldaCSV = str | int | float | bool

logger = logging.getLogger(__name__)

COLUMNAS = (
    "Unidad Territorial",
    "Variable",
    "Subsistema",
    "Valor",
    "Sentido",
    "Categoría",
    "Descripción",
    "Año",
    "Periodo",
    "ID Indicador",
    "Unidad",
    "Fuente",
    "Estado",
)

CAMPOS_ADICIONALES = {
    "Periodo": "PERIODO",
    "ID Indicador": "ID_INDICADOR",
    "Unidad": "UNIDAD",
    "Estado": "ESTADO",
}


def _objeto(valor: object, contexto: str) -> ObjetoJSON:
    """Validar que un elemento del archivo tenga estructura de objeto JSON."""
    if not isinstance(valor, dict):
        raise TypeError(f"Se esperaba un objeto JSON en {contexto}.")
    return cast(ObjetoJSON, valor)


def _registros(comuna: ObjetoJSON, año: int) -> list[ObjetoJSON]:
    """Obtener los registros del año, admitiendo listas y bloques con DATOS."""
    contenido = comuna.get(str(año))
    if contenido is None:
        return []

    if isinstance(contenido, dict):
        contenido = _objeto(contenido, str(año)).get("DATOS")

    if not isinstance(contenido, list):
        raise TypeError(f"Se esperaba una lista de registros para el año {año}.")

    return [_objeto(registro, f"registro de {año}") for registro in contenido]


def _celda(valor: object, campo: str) -> CeldaCSV:
    """Preparar un escalar para el CSV y representar las ausencias como NaN."""
    if valor is None or valor == "":
        return "NaN"

    if not isinstance(valor, (str, int, float, bool)):
        raise TypeError(f"El campo {campo} debe contener un valor escalar o null.")

    if isinstance(valor, float) and not math.isfinite(valor):
        raise ValueError(f"El campo {campo} contiene un número no finito.")

    return valor


def _fuente(valor: object) -> CeldaCSV:
    """Extraer el nombre de la fuente o, en su ausencia, su institución o ID."""
    if isinstance(valor, dict):
        fuente = _objeto(valor, "FUENTE")
        valor = fuente.get("nombre") or fuente.get("institucion") or fuente.get("id")

    return _celda(valor, "FUENTE")


def _fila(nombre: str, año: int, registro: ObjetoJSON) -> dict[str, CeldaCSV]:
    """Validar la observación comunal y seleccionar las columnas del CSV."""
    nivel = registro.get("NIVEL")
    if nivel is not None and nivel != "comuna":
        raise ValueError(f"El registro de {nombre} en {año} no es de nivel comunal.")

    variable = registro.get("INDICADOR")
    if not isinstance(variable, str) or not variable.strip():
        raise ValueError(f"Falta el nombre del indicador de {nombre} en {año}.")

    valor = registro.get("VALOR")
    if valor is not None and (
        isinstance(valor, bool) or not isinstance(valor, (int, float))
    ):
        raise TypeError(f"VALOR debe ser numérico o null: {nombre}, {variable}, {año}.")

    metadatos = registro.get("METADATOS_INDICADOR")
    atributos = _objeto({} if metadatos is None else metadatos, "METADATOS_INDICADOR")

    fila: dict[str, CeldaCSV] = {
        "Unidad Territorial": nombre,
        "Variable": variable,
        "Subsistema": _celda(registro.get("TEMA"), "TEMA"),
        "Valor": _celda(valor, "VALOR"),
        "Sentido": "NaN",
        "Categoría": "NaN",
        "Descripción": _celda(atributos.get("descripcion"), "descripcion"),
        "Año": año,
        "Fuente": _fuente(registro.get("FUENTE")),
    }

    fila.update(
        {
            columna: _celda(registro.get(campo), campo)
            for columna, campo in CAMPOS_ADICIONALES.items()
        }
    )

    return fila


def _escribir_csv(
    contenido: ObjetoJSON, destino: Path, años: tuple[int, ...]
) -> dict[int, int]:
    """
    Escribir el CSV y devolver la cantidad de registros por año.

    El destino se sustituye solo si todos los años solicitados tienen registros
    y las observaciones son válidas. La cobertura comunal parcial se informa.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    cobertura: dict[int, int] = dict.fromkeys(años, 0)
    cantidades: dict[int, int] = dict.fromkeys(años, 0)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=destino.parent,
        suffix=".tmp",
        delete=False,
    ) as archivo:
        temporal = Path(archivo.name)
        try:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
            escritor.writeheader()
            for nombre, valor in contenido.items():
                comuna = _objeto(valor, nombre)
                for año in años:
                    registros = _registros(comuna, año)
                    if registros:
                        cobertura[año] += 1
                    for registro in registros:
                        escritor.writerow(_fila(nombre, año, registro))  # type: ignore
                        cantidades[año] += 1

            faltantes = [año for año, cantidad in cantidades.items() if cantidad == 0]
            if faltantes:
                raise ValueError(
                    f"No hay registros disponibles para los años: {faltantes}."
                )

        except BaseException:
            archivo.close()
            temporal.unlink(missing_ok=True)
            raise

    try:
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)
    for año in años:
        logger.info(
            "Año %s: %s registros, %s/%s comunas.",
            año,
            cantidades[año],
            cobertura[año],
            len(contenido),
        )

        if cobertura[año] < len(contenido):
            logger.warning(
                "Año %s: %s comunas sin registros.",
                año,
                len(contenido) - cobertura[año],
            )

    return cantidades


def convertir_datos_comunas(
    archivo_json: Path, archivo_csv: Path, años: tuple[int, ...]
) -> Path:
    """
    Exportar los años seleccionados del JSON comunal a un archivo CSV.

    Parameters
    ----------
    archivo_json : pathlib.Path
        JSON del descargador, organizado por comuna y año.
    archivo_csv : pathlib.Path
        Archivo de destino, distinto del JSON de entrada.
    años : tuple of int
        Años que se deben exportar. Cada año debe tener al menos un registro.

    Returns
    -------
    pathlib.Path
        Ruta del CSV escrito en UTF-8, separado por comas.

    Notes
    -----
    Subsistema conserva provisionalmente TEMA y Sentido queda como NaN. Se
    aceptan listas por año o bloques con DATOS. Se mantienen los períodos
    originales sin agregar observaciones mensuales o de varios años. Los
    metadatos constantes y SIN_PERIODO no se exportan. Los valores null se
    escriben como NaN. La ausencia parcial de comunas se informa en el registro;
    si falta un año completo o hay registros inválidos, no se sustituye el CSV.
    """
    if not años or any(type(año) is not int or not 1 <= año <= 9999 for año in años):
        raise ValueError("años debe contener enteros entre 1 y 9999.")

    if len(set(años)) != len(años):
        raise ValueError("Los años seleccionados no deben repetirse.")

    if archivo_json.resolve() == archivo_csv.resolve():
        raise ValueError("El CSV de salida debe ser distinto del JSON de entrada.")

    with archivo_json.open(encoding="utf-8-sig") as archivo:
        contenido = _objeto(json.load(archivo), "raíz del archivo")

    cantidades = _escribir_csv(contenido, archivo_csv, años)
    logger.info("CSV guardado en %s (%s filas).", archivo_csv, sum(cantidades.values()))
    return archivo_csv
