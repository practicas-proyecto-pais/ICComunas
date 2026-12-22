"""Compartir la lectura numérica y los cocientes de los indicadores derivados."""

from collections.abc import Collection
from math import isfinite

from ..infraestructura.observaciones import numero_publicado
from .clasificacion import CAMPOS_BASE

ESTADOS_SIN_VALOR = ("reservado", "reservado_o_sin_dato", "sin_dato")


def fila_derivada(insumo: dict[str, str]) -> dict[str, str]:
    """Copiar el contexto de un insumo sin atribuir sus textos al nuevo indicador."""
    return {**insumo, **dict.fromkeys(CAMPOS_BASE, "NaN")}


def valor_insumo(
    fila: dict[str, str], *, estados_invalidos: Collection[str] = ESTADOS_SIN_VALOR
) -> float | None:
    """Leer un valor publicado, conservando los estados inválidos indicados por cada derivado."""
    if fila.get("Estado") in estados_invalidos:
        return None

    try:
        return numero_publicado(fila["Valor"])
    except (ValueError, TypeError):
        return None


def calcular_cociente(
    numerador: float | None, denominador: float | None, factor: float
) -> float | None:
    """Calcular un cociente finito con insumos observados y denominador positivo."""
    if numerador is None or denominador is None or denominador <= 0:
        return None

    valor = factor * numerador / denominador
    return valor if isfinite(valor) else None
