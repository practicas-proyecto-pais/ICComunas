"""
Descargar estimaciones comunales oficiales de pobreza elaboradas a partir de CASEN.

Los indicadores del MDSF se obtienen mediante Observatorio Público. El método
de estimación para áreas pequeñas (SAE) combina encuesta y antecedentes auxiliares.
Se conservan los porcentajes e intervalos publicados, con su período y procedencia.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from recoleccion_datos.fuentes.observatorio_publico import (
    _observaciones,
)
from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    guardar_observaciones,
)
from recoleccion_datos.preparacion.clasificacion import cargar_excepciones_temporales

INDICADORES = ("casen_pobreza_ingresos", "casen_pobreza_multidimensional")
URL_PUBLICACION = (
    "https://observatorio.ministeriodesarrollosocial.gob.cl/pobreza-comunal"
)


def recolectar_casen(
    configuracion: ConfiguracionFuente,
    año: int,
    url_base: str = "https://observatoriopublico.cl/api/v1",
) -> Path:
    """
    Descargar los indicadores comunales de pobreza para el año solicitado.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas temporales y condiciones de descarga.
    año : int
        Año de estudio. Se aceptan años y rangos que lo contienen.
    url_base : str, default='https://observatoriopublico.cl/api/v1'
        API que difunde las estimaciones oficiales.

    Returns
    -------
    pathlib.Path
        Tabla larga con porcentajes, intervalos, períodos y fuente publicados.

    Notes
    -----
    La pobreza multidimensional corresponde a la incidencia publicada.
    Se conserva la identidad observatorio_publico:identificador para aplicar
    las clasificaciones existentes. Las definiciones dependen de cada edición.

    Ingreso laboral promedio, ingresos de ocupados con postgrado, Gini y
    empleadores jóvenes requieren otros productos o una estimación específica.
    La disponibilidad de CASEN depende de sus años de levantamiento.
    """
    archivo = descargar_archivo(
        f"{url_base.rstrip('/')}/indicadores.json", "catalogo.json", configuracion
    )
    catalogo = json.loads(archivo.read_text(encoding="utf-8"))
    observaciones = (
        replace(registro, url_institucion=f"{URL_PUBLICACION}-{registro.año}")
        for registro in _observaciones(
            catalogo,
            INDICADORES,
            configuracion,
            url_base,
            año,
            cargar_excepciones_temporales(configuracion.archivo_clasificacion),
        )
    )
    return guardar_observaciones(
        observaciones,
        configuracion,
        conjunto="observatorio_publico",
        metadatos={
            "año": año,
            "indicadores": INDICADORES,
            "fuente": "Ministerio de Desarrollo Social y Familia, estimaciones comunales CASEN",
            "url": URL_PUBLICACION,
            "via": url_base,
            "metodo": "Estimaciones oficiales para áreas pequeñas (SAE), descargadas sin recalcular",
            "publicacion": catalogo["generado"],
        },
    )
