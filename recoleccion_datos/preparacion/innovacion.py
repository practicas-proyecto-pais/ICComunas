"""Preparar tasas de innovación con denominadores comunales del mismo año."""

from __future__ import annotations

from collections import defaultdict

from ..infraestructura.observaciones import numero_publicado
from ._derivados import fila_derivada
from .clasificacion import Clasificaciones, anotaciones_csv


def tasas_corfo(
    filas: list[dict[str, str]], clasificaciones: Clasificaciones
) -> list[dict[str, str]]:
    """
    Expresar proyectos CORFO por cada mil empresas del mismo territorio y período.

    Parameters
    ----------
    filas : list of dict
        Observaciones clasificadas y homologadas, incluidos los totales del SII.
    clasificaciones : dict
        Decisiones manuales del registro central.

    Returns
    -------
    list of dict
        Tasas adicionales. Los denominadores ausentes, repetidos, reservados o
        no positivos producen NaN. Solo se enlazan CUT homologados del mismo año.
    """
    empresas: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for fila in filas:
        if (
            fila["ID Clasificación"] == "sii/empresas:sii_numero_de_empresas"
            and fila["CUT homologado"] != "NaN"
        ):
            empresas[fila["CUT homologado"], fila["Periodo"]].append(fila)

    resultado = []
    identificador = "corfo_proyectos_por_1000_empresas"
    for fila in filas:
        if fila["ID Clasificación"] != "corfo:corfo_proyectos_adjudicados":
            continue

        denominadores = empresas.get((fila["CUT homologado"], fila["Periodo"]), [])
        total = (
            numero_publicado(denominadores[0]["Valor"])
            if len(denominadores) == 1
            else None
        )
        proyectos = numero_publicado(fila["Valor"])
        valor = (
            1000 * proyectos / total
            if proyectos is not None and total is not None and total > 0
            else None
        )
        nueva = fila_derivada(fila)
        nueva.update(
            {
                "ID Indicador": identificador,
                "ID Clasificación": f"corfo:{identificador}",
                "Variable": "Proyectos InnovaChile CORFO por cada 1.000 empresas",
                "Valor": "NaN" if valor is None else str(valor),
                "Unidad": "proyectos por 1.000 empresas",
                "Estado": "sin_denominador_valido" if valor is None else "calculado",
                "Fuente": "CORFO, InnovaChile, y SII, estadísticas de empresas",
                "Descripción": (
                    "1.000 por proyectos de las convocatorias del informe CORFO dividido "
                    "por el total de empresas SII de la misma comuna y año. Localización "
                    "administrativa del beneficiario y domicilio tributario. No es una "
                    "proporción de empresas únicas ni cubre toda la innovación empresarial."
                ),
                "URL Fuente": fila["URL Fuente"]
                + " | https://www.sii.cl/sobre_el_sii/empresas/EMPRESAS.zip",
                "Notas": f"Proyectos: {proyectos}. Total de empresas: {total}.",
            }
        )
        nueva.update(anotaciones_csv(clasificaciones, "corfo", identificador))
        resultado.append(nueva)

    return resultado
