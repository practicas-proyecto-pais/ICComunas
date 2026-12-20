"""Seleccionar períodos anuales y excepciones temporales declaradas por indicador."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from datetime import date
from typing import NotRequired, TypedDict, cast


class ExcepcionTemporal(TypedDict):
    """Declarar un año adyacente y los insumos necesarios para una variable."""

    año_estudio: int
    año_admitido: int
    motivo: str
    insumos: NotRequired[list[str]]


type ExcepcionesTemporales = dict[str, ExcepcionTemporal]


def años_para_fuente(
    año: int, excepciones: Mapping[str, ExcepcionTemporal], fuente: str
) -> set[int]:
    """Identificar los años auxiliares declarados para una fuente o sus insumos."""
    return {
        ficha["año_admitido"]
        for clave, ficha in excepciones.items()
        if ficha["año_estudio"] == año
        and any(
            k.split(":", 1)[0].split("/", 1)[0] == fuente
            for k in (clave, *ficha.get("insumos", []))
        )
    }


def validar_excepciones(
    contenido: object, claves: Collection[str]
) -> ExcepcionesTemporales:
    """Validar años adyacentes, motivos e identificadores del registro canónico."""
    if not isinstance(contenido, dict):
        raise TypeError("excepciones_temporales debe ser un objeto por indicador.")

    resultado: ExcepcionesTemporales = {}
    for clave, ficha in contenido.items():
        obligatorios = {"año_estudio", "año_admitido", "motivo"}
        if clave not in claves or not isinstance(ficha, dict):
            raise ValueError(f"Excepción temporal sin indicador registrado: {clave}.")

        if not obligatorios <= ficha.keys() or ficha.keys() - obligatorios - {
            "insumos"
        }:
            raise ValueError(f"Campos inválidos en la excepción temporal de {clave}.")

        estudio, admitido = ficha["año_estudio"], ficha["año_admitido"]
        if (
            type(estudio) is not int
            or type(admitido) is not int
            or not 1000 <= estudio <= 9999
            or not 1000 <= admitido <= 9999
            or abs(estudio - admitido) != 1
        ):
            raise ValueError(f"La excepción de {clave} debe declarar años adyacentes.")

        if not isinstance(ficha["motivo"], str) or not ficha["motivo"].strip():
            raise ValueError(f"Falta el motivo de la excepción temporal de {clave}.")

        insumos = ficha.get("insumos", [])
        if not isinstance(insumos, list) or any(
            not isinstance(k, str) or k not in claves or k == clave for k in insumos
        ):
            raise ValueError(f"Insumos inválidos en la excepción temporal de {clave}.")

        if len(set(insumos)) != len(insumos):
            raise ValueError(f"Insumos repetidos en la excepción temporal de {clave}.")

        resultado[clave] = cast(ExcepcionTemporal, {**ficha, "insumos": list(insumos)})

    return resultado


def periodo_admitido(
    periodo: str,
    año: int,
    clave: str,
    excepciones: Mapping[str, ExcepcionTemporal],
) -> bool:
    """Admitir el período principal o un año alternativo expresamente declarado."""
    if incluye_año(periodo, año):
        return True

    return any(
        ficha["año_estudio"] == año
        and periodo.strip() == str(ficha["año_admitido"])
        and clave in (indicador, *ficha.get("insumos", []))
        for indicador, ficha in excepciones.items()
    )


def seleccionar_periodos(
    filas: list[dict[str, str]],
    año: int,
    excepciones: Mapping[str, ExcepcionTemporal],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, object]]]:
    """
    Priorizar el período del estudio y registrar cada excepción aplicada.

    Parameters
    ----------
    filas : list of dict
        Observaciones y derivados ya calculados, con sus períodos originales.
    año : int
        Año único de referencia del estudio.
    excepciones : mapping
        Excepciones validadas por indicador y sus insumos opcionales.

    Returns
    -------
    completas, para_icc, aplicadas : tuple
        Selección principal más insumos auxiliares, selección para el índice y
        motivos de las excepciones utilizadas. Una observación del período
        principal impide sustituir el indicador por otro año, incluso con NaN.
        La elección es común a todas las comunas del indicador.
    """
    grupos: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fila in filas:
        grupos[fila["ID Clasificación"]].append(fila)

    seleccionadas = []
    aplicadas: list[dict[str, object]] = []
    auxiliares: set[tuple[str, str]] = set()
    for clave, observaciones in grupos.items():
        principales = [f for f in observaciones if incluye_año(f["Periodo"], año)]
        ficha = excepciones.get(clave)
        if principales:
            seleccionadas.extend(principales)
        elif ficha is not None and ficha["año_estudio"] == año:
            periodo = str(ficha["año_admitido"])
            alternativas = [f for f in observaciones if f["Periodo"].strip() == periodo]
            if alternativas:
                seleccionadas.extend(alternativas)
                auxiliares.update((k, periodo) for k in ficha.get("insumos", []))
                aplicadas.append(
                    {
                        "ID Clasificación": clave,
                        **ficha,
                        "periodo_original": periodo,
                        "observaciones": len(alternativas),
                    }
                )

    filas_principales = {id(f) for f in seleccionadas}
    completas = [
        f
        for f in filas
        if id(f) in filas_principales
        or (f["ID Clasificación"], f["Periodo"].strip()) in auxiliares
    ]
    return completas, seleccionadas, aplicadas


def incluye_año(periodo: str, año: int) -> bool:
    """
    Comprobar años, rangos anuales e intervalos de fechas publicados.

    Parameters
    ----------
    periodo : str
        Año, rango anual o intervalo ISO de fechas publicado por la fuente.
    año : int
        Año solicitado para la extracción.

    Returns
    -------
    bool
        True si el período incluye el año. Un intervalo de fechas conserva
        su alcance parcial. Los meses aislados y los rangos inválidos se rechazan.
    """
    coincidencia = re.fullmatch(r"\s*(\d{4})(?:\s*[-–—/]\s*(\d{4}))?\s*", periodo)
    if coincidencia is None:
        fechas = re.fullmatch(r"\s*(\d{4}-\d{2}-\d{2})/(\d{4}-\d{2}-\d{2})\s*", periodo)
        if fechas is None:
            return False

        try:
            inicio_fecha, fin_fecha = (date.fromisoformat(v) for v in fechas.groups())
        except ValueError:
            return False

        return inicio_fecha <= fin_fecha and inicio_fecha.year <= año <= fin_fecha.year

    inicio = int(coincidencia[1])
    fin = int(coincidencia[2] or coincidencia[1])
    return inicio <= año <= fin
