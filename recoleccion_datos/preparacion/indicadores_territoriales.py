"""Derivar superficie, incendios y permisos relativos con comunas y períodos compatibles."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import cast

from ._derivados import (
    ESTADOS_SIN_VALOR,
    calcular_cociente,
    fila_derivada,
    valor_insumo,
)
from .clasificacion import Clasificaciones, anotaciones_csv

CONJUNTO = "observatorio_publico/derivados"
POBLACION = "observatorio_publico:poblacion"
DENSIDAD = "observatorio_publico:densidad"
INCENDIOS = "observatorio_publico:conaf_incendios"
VIVIENDAS = "observatorio_publico:viviendas"
VIVIENDAS_APROBADAS = "observatorio_publico:minvu_viviendas_aprobadas"
SUPERFICIE = f"{CONJUNTO}:superficie_comunal_km2"
TASA_INCENDIOS = f"{CONJUNTO}:conaf_incendios_por_100_km2"
TASA_VIVIENDAS = f"{CONJUNTO}:minvu_viviendas_aprobadas_por_1000_viviendas"
INSTITUCIONES = {
    SUPERFICIE: "https://observatoriopublico.cl/indicador/densidad/",
    TASA_INCENDIOS: "https://www.conaf.cl/centro-documental/resumen-de-ocurrencia-y-dano-por-comuna-1985-2023/",
    TASA_VIVIENDAS: "https://centrodeestudios.minvu.gob.cl/",
}
FUENTES = {
    SUPERFICIE: "Elaboración sobre población y densidad censales del INE vía Observatorio Público",
    TASA_INCENDIOS: "Elaboración sobre incendios CONAF y superficie DPA 2018 reconstruida vía Observatorio Público",
    TASA_VIVIENDAS: "Elaboración sobre permisos MINVU y viviendas particulares INE vía Observatorio Público",
}

DEFINICIONES = (
    (SUPERFICIE, POBLACION, DENSIDAD, 1.0, "personas", "hab/km²", "km²"),
    (
        TASA_INCENDIOS,
        INCENDIOS,
        SUPERFICIE,
        100.0,
        "incendios",
        "km²",
        "incendios por 100 km²",
    ),
    (
        TASA_VIVIENDAS,
        VIVIENDAS_APROBADAS,
        VIVIENDAS,
        1000.0,
        "viviendas",
        "viviendas",
        "viviendas aprobadas por 1.000 viviendas",
    ),
)


def _periodo_valido(fila: dict[str, str], temporada: bool) -> bool:
    """Exigir un año censal o una temporada consecutiva con año inicial explícito."""
    periodo = fila["Periodo"]
    if temporada:
        partes = periodo.split("-")
        return (
            bool(re.fullmatch(r"\d{4}-\d{4}", periodo))
            and int(partes[1]) == int(partes[0]) + 1
            and fila.get("Año") == partes[0]
        )

    return bool(re.fullmatch(r"\d{4}", periodo)) and fila.get("Año") == periodo


def _valor_unico(filas: list[dict[str, str]], unidad: str) -> float | None:
    """Rechazar duplicados, reservas, unidades incompatibles y valores negativos."""
    if len(filas) != 1 or filas[0]["Unidad"] != unidad:
        return None

    valor = valor_insumo(
        filas[0], estados_invalidos=(*ESTADOS_SIN_VALOR, "insumos_no_validos")
    )
    return valor if valor is not None and valor >= 0 else None


def _agrupar(
    filas: list[dict[str, str]], numerador: str, denominador: str, temporada: bool
) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    """Agrupar los insumos por identificador, CUT y período publicado compatible."""
    grupos: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for fila in filas:
        clave, codigo = fila["ID Clasificación"], fila["CUT homologado"]
        if clave not in (numerador, denominador) or not re.fullmatch(r"\d{5}", codigo):
            continue

        if _periodo_valido(fila, temporada and clave == numerador):
            grupos[clave, codigo, fila["Periodo"]].append(fila)

    return grupos


def _fila_derivada(
    filas_n: list[dict[str, str]],
    filas_d: list[dict[str, str]],
    clasificaciones: Clasificaciones,
    clave: str,
    numerador: str,
    denominador: str,
    unidad: str,
    factor: float,
    valor_n: float | None,
    valor_d: float | None,
    urls: str,
    periodo: str,
    periodo_d: str,
) -> dict[str, str]:
    """Construir la observación con el período del fenómeno y la procedencia del cociente."""
    nueva = fila_derivada((filas_n or filas_d)[0])
    valor = calcular_cociente(valor_n, valor_d, factor)
    if (
        valor is not None
        and clave == SUPERFICIE
        and (valor <= 0 or nueva["CUT homologado"] == "12202")
    ):
        valor = None

    ficha = clasificaciones[clave]
    identificador = clave.split(":", 1)[1]
    nueva.update(
        {
            "ID Indicador": identificador,
            "ID Clasificación": clave,
            "Conjunto de datos": CONJUNTO,
            "Variable": cast(str, ficha["Nombre"]),
            "Descripción": cast(str, ficha["Descripción"]),
            "Periodo": periodo,
            "Año": periodo[:4],
            "Valor": "NaN" if valor is None else str(valor),
            "Unidad": unidad,
            "Estado": "calculado" if valor is not None else "insumos_no_validos",
            "Fuente": FUENTES[clave],
            "URL Fuente": urls,
            "URL Institución": INSTITUCIONES[clave],
            "Nombre ICC": "NaN",
            "Grupo de revisión": "NaN",
            "Comentarios de clasificación": "NaN",
            "En estudio 2016": "false",
            "Límite inferior": "NaN",
            "Límite superior": "NaN",
            "Notas": (
                f"Numerador: {valor_n}, período {periodo}. "
                f"Denominador: {valor_d}, período {periodo_d}. "
                f"Fórmula: {factor:g} × {numerador} / {denominador}."
            ),
        }
    )
    nueva.update(anotaciones_csv(clasificaciones, CONJUNTO, identificador))
    return nueva


def _cociente(
    filas: list[dict[str, str]],
    clasificaciones: Clasificaciones,
    definicion: tuple[str, str, str, float, str, str, str],
) -> list[dict[str, str]]:
    """Enlazar insumos únicos y conservar la temporada de incendios frente al área censal."""
    clave, numerador, denominador, factor, unidad_n, unidad_d, unidad = definicion
    if clave not in clasificaciones:
        return []

    temporada = clave == TASA_INCENDIOS
    grupos = _agrupar(filas, numerador, denominador, temporada)
    temporadas = {p for k, _, p in grupos if k == numerador}
    territorios = {(c, p) for k, c, p in grupos if k == numerador}
    for k, codigo, periodo in grupos:
        if k == denominador:
            if temporada:
                territorios.update((codigo, p) for p in temporadas if p[-4:] == periodo)
            else:
                territorios.add((codigo, periodo))

    urls = " | ".join(
        sorted(
            {
                f["URL Fuente"]
                for f in filas
                if f["ID Clasificación"] in (numerador, denominador)
            }
        )
    )
    resultado = []
    for codigo, periodo in sorted(territorios):
        periodo_d = periodo[-4:] if temporada else periodo
        filas_n = grupos.get((numerador, codigo, periodo), [])
        filas_d = grupos.get((denominador, codigo, periodo_d), [])
        resultado.append(
            _fila_derivada(
                filas_n,
                filas_d,
                clasificaciones,
                clave,
                numerador,
                denominador,
                unidad,
                factor,
                _valor_unico(filas_n, unidad_n),
                _valor_unico(filas_d, unidad_d),
                urls,
                periodo,
                periodo_d,
            )
        )

    return resultado


def indicadores_territoriales(
    filas: list[dict[str, str]],
    clasificaciones: Clasificaciones,
) -> list[dict[str, str]]:
    """
    Derivar superficie, incendios relativos y viviendas aprobadas por mil viviendas.

    Parameters
    ----------
    filas : list of dict
        Observaciones homologadas. Los cocientes censales exigen CUT, año y
        período anual coincidentes. Incendios utiliza el área reconstruida con
        el censo del año final de la temporada, cuya geometría es DPA 2018.
        Los permisos y las viviendas particulares utilizan el mismo año.
    clasificaciones : dict
        Fichas completas de los derivados habilitados. La superficie y los
        incendios son neutros. Los permisos relativos tienen sentido positivo.

    Returns
    -------
    list of dict
        Observaciones calculadas, con NaN ante insumos inválidos o duplicados.
        Conserva los insumos originales, ceros publicados y la temporada CONAF.
        Antártica mantiene superficie faltante.
    """
    resultado: list[dict[str, str]] = []
    for definicion in DEFINICIONES:
        resultado.extend(_cociente(filas + resultado, clasificaciones, definicion))

    return resultado
