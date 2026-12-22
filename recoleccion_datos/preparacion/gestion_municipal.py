"""Medir la desviación de ejecución municipal frente al presupuesto vigente."""

from __future__ import annotations

from ..infraestructura.observaciones import numero_publicado
from ._derivados import fila_derivada
from .clasificacion import Clasificaciones, anotaciones_csv

EJECUCION = "sinim_observatorio:sinim_base_iadm_125"
DESVIACION = "sinim/derivados:sinim_desviacion_ejecucion_presupuestaria"


def indicadores_gestion(
    filas: list[dict[str, str]], clasificaciones: Clasificaciones
) -> list[dict[str, str]]:
    """Calcular la distancia absoluta al 100 % y conservar sobrejecuciones publicadas."""
    resultado = []
    for fila in filas:
        if fila["ID Clasificación"] != EJECUCION:
            continue

        valor = numero_publicado(fila["Valor"])
        if valor is not None and valor < 0:
            valor = None

        nueva = fila_derivada(fila)
        nueva.update(
            {
                "ID Indicador": DESVIACION.split(":", 1)[1],
                "ID Clasificación": DESVIACION,
                "Conjunto de datos": "sinim/derivados",
                "Variable": "Desviación de la ejecución respecto del presupuesto vigente",
                "Descripción": "Distancia absoluta, en puntos porcentuales, entre el gasto devengado como porcentaje del presupuesto vigente y el 100 %.",
                "Valor": "NaN" if valor is None else str(abs(valor - 100)),
                "Unidad": "puntos porcentuales",
                "Estado": "calculado" if valor is not None else "insumos_no_validos",
                "Fuente": "Elaboración sobre SINIM, SUBDERE, vía Observatorio Público",
                "Notas": f"Fórmula: abs({EJECUCION} - 100). Valor publicado: {valor}. Período: {fila['Periodo']}. Mide ajuste de ejecución al presupuesto vigente.",
            }
        )
        nueva.update(
            anotaciones_csv(
                clasificaciones, "sinim/derivados", DESVIACION.split(":", 1)[1]
            )
        )
        resultado.append(nueva)

    return resultado
