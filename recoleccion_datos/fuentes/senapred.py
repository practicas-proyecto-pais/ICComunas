"""
Obtener el índice y los componentes comunales de factores subyacentes del riesgo.

La segunda ronda de SENAPRED corresponde a 2024–2025. Cada observación mantiene
ese período de la ronda y el año de aplicación de la comuna en el campo año.
Los puntajes se descargan tal como están publicados, con sus informes de respaldo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    FuenteAusente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)
from recoleccion_datos.preparacion.periodos import incluye_año

URL_SERVICIO = (
    "https://visor-grd.senapred.gob.cl/arcgis/rest/services/"
    "Factores_Subyacentes/Comparaci%C3%B3nICFSR/FeatureServer/0"
)
URL_PUBLICACION = "https://senapred.cl/factores-subyacentes/"
PERIODO_RONDA = "2024-2025"
COMPONENTES = {
    "c2_icfsr": "Índice comunal de factores subyacentes del riesgo de desastres",
    "c2_ot": "Factores subyacentes de ordenamiento territorial",
    "c2_cc": "Factores subyacentes de cambio climático y recursos naturales",
    "c2_soc": "Factores subyacentes socioeconómicos y demográficos",
    "c2_gob": "Factores subyacentes de gobernanza",
}


def convertir_resultados(datos: dict[str, Any], url: str) -> list[Observacion]:
    """
    Convertir los cinco puntajes publicados con su período y año de aplicación.

    Parameters
    ----------
    datos : dict
        Respuesta JSON del servicio ArcGIS de la segunda ronda de SENAPRED.
    url : str
        Dirección de la consulta usada como procedencia de las observaciones.

    Returns
    -------
    list of Observacion
        Índice total y cuatro componentes por comuna, conservando sus puntajes
        publicados, el año de aplicación y el enlace al informe individual.

    Raises
    ------
    ValueError
        Si el servicio declara un error, una tabla incompleta o un año fuera de la ronda.
    """
    if datos.get("error") or datos.get("exceededTransferLimit"):
        raise ValueError("SENAPRED entregó un error o una tabla incompleta.")

    observaciones: list[Observacion] = []
    for registro in datos["features"]:
        fila = registro["attributes"]
        año = fila.get("c2_aplica")
        if año not in (2024, 2025):
            raise ValueError(f"Año de aplicación inesperado en SENAPRED: {año}")

        for campo, nombre in COMPONENTES.items():
            observaciones.append(
                Observacion(
                    territorio=fila["comuna"],
                    codigo=fila["cut_com"].zfill(5),
                    variable=nombre,
                    nombre_base=campo if campo in fila else None,
                    identificador=f"senapred_{campo}",
                    valor=numero_publicado(fila.get(campo)),
                    año=año,
                    periodo=PERIODO_RONDA,
                    unidad="puntuación publicada",
                    fuente="SENAPRED, Índice Comunal de Factores Subyacentes del Riesgo",
                    url=url,
                    url_institucion=URL_PUBLICACION,
                    estado="ronda_2024_2025",
                    descripcion=f"{nombre}. Segunda ronda de autodiagnóstico municipal.",
                    notas=f"Año de aplicación: {año}. Informe: {fila.get('c2_informe') or 'Sin informe publicado'}.",
                )
            )

    return observaciones


def recolectar_senapred(configuracion: ConfiguracionFuente, año: int) -> Path:
    """
    Descargar los resultados de la ronda 2024–2025 que contiene el año solicitado.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas temporales y condiciones de descarga.
    año : int
        Año de estudio comprendido en la ronda.

    Returns
    -------
    pathlib.Path
        Tabla con el índice total y sus cuatro componentes por comuna.

    Notes
    -----
    La ronda agrupa aplicaciones realizadas en 2024 y 2025. El año individual
    se conserva para distinguirlo del período de la ronda. Estos indicadores
    describen factores subyacentes del riesgo y antecedentes de gestión local.
    La selección de este índice o de sus componentes corresponde al análisis ICC.
    """
    if not incluye_año(PERIODO_RONDA, año):
        raise FuenteAusente(
            f"La ronda SENAPRED disponible corresponde a {PERIODO_RONDA}."
        )

    consulta = urlencode(
        {"where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json"}
    )
    url = f"{URL_SERVICIO}/query?{consulta}"
    archivo = descargar_archivo(url, "factores_subyacentes.json", configuracion)
    datos = json.loads(archivo.read_text(encoding="utf-8"))
    return guardar_observaciones(
        convertir_resultados(datos, url),
        configuracion,
        conjunto="senapred",
        metadatos={
            "periodo": PERIODO_RONDA,
            "fuente": "SENAPRED",
            "url": URL_PUBLICACION,
        },
    )
