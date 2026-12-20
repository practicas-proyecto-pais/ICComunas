"""Fijar las publicaciones y parámetros de los recolectores del estudio anual."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ..fuentes.casen import recolectar_casen
from ..fuentes.censo import recolectar_censo
from ..fuentes.corfo import recolectar_corfo
from ..fuentes.cplt import recolectar_cplt, recolectar_dai
from ..fuentes.observatorio_publico import recolectar_observatorio_actualizado
from ..fuentes.retc import recolectar_retc
from ..fuentes.senapred import recolectar_senapred
from ..fuentes.sies import recolectar_sies
from ..fuentes.sii import recolectar_sii
from ..fuentes.sinim import recolectar_sinim_observatorio
from ..preparacion.gestion_municipal import indicadores_gestion
from ..preparacion.indicadores_sii import indicadores_sii
from ..preparacion.indicadores_territoriales import indicadores_territoriales
from ..preparacion.innovacion import tasas_corfo
from .observaciones import ConfiguracionFuente, FuenteAusente

PREPARADORES_INDICADORES = (
    tasas_corfo,
    indicadores_sii,
    indicadores_territoriales,
    indicadores_gestion,
)


def _publicacion_ausente(configuracion: ConfiguracionFuente, motivo: str) -> Path:
    """Informar una ausencia prevista sin intentar descargar otra publicación."""
    raise FuenteAusente(motivo)


def _recolector_censo(año: int) -> partial[Path]:
    """Habilitar únicamente la edición censal implementada."""
    if año != 2024:
        return partial(
            _publicacion_ausente,
            motivo="El recolector censal implementado corresponde a 2024.",
        )

    return partial(
        recolectar_censo,
        url_personas="https://storage.googleapis.com/bktdescargascenso2024/personas_censo2024.zip",
        url_diccionario="https://censo2024.ine.gob.cl/wp-content/uploads/2025/12/diccionario_variables_censo2024.xlsx",
        url_viviendas="https://storage.googleapis.com/bktdescargascenso2024/viviendas_censo2024.zip",
        tamaño_bloque=250000,
        niveles_profesionales=(9, 10, 11),
    )


def recolectores(año: int) -> dict[str, partial[Path] | partial[tuple[Path, Path]]]:
    """
    Vincular las publicaciones conocidas con el año solicitado.

    Parameters
    ----------
    año : int
        Año del estudio que se entrega a los recolectores anuales.

    Returns
    -------
    dict of str to functools.partial
        Recolectores por fuente con sus publicaciones y argumentos configurados.
        Cada llamada recibe ConfiguracionFuente y devuelve una o dos rutas CSV.
        Las publicaciones no configuradas notifican FuenteAusente al llamarlas.
    """
    return {
        "senapred": partial(recolectar_senapred, año=año),
        "corfo": partial(recolectar_corfo, año=año, url=URLS_CORFO.get(año, "")),
        "censo_2024": _recolector_censo(año),
        "sii": partial(
            recolectar_sii,
            año=año,
            url_empresas="https://www.sii.cl/sobre_el_sii/empresas/EMPRESAS.zip",
            url_inscripciones="https://www.sii.cl/sobre_el_sii/estadisticas/ciclo_de_vida/Ciclo_Vida.zip",
        ),
        "cplt": partial(
            recolectar_cplt,
            año=año,
            url=URLS_CPLT.get(año, ""),
            cantidad_esperada=345,
            ejecutable_pdftotext="pdftotext",
        )
        if año in URLS_CPLT
        else partial(
            _publicacion_ausente,
            motivo="No hay una publicación CPLT configurada para ese año.",
        ),
        "sies": partial(
            recolectar_sies,
            año=año,
            url_pagina="https://www.mifuturo.cl/bases-de-datos-de-matriculados/",
            ejecutable_tar="tar",
        ),
        "retc": partial(
            recolectar_retc,
            año=año,
            url_api="https://datosretc.mma.gob.cl/api/3/action",
        ),
        "casen_2024": partial(
            recolectar_casen, año=año, url_base="https://observatoriopublico.cl/api/v1"
        ),
        "observatorio_publico": partial(
            recolectar_observatorio_actualizado,
            año=año,
            url_base="https://observatoriopublico.cl/api/v1",
        ),
        "sinim_observatorio": partial(
            recolectar_sinim_observatorio,
            url="https://observatoriopublico.cl/datos/sinim.zip",
        ),
        "cplt_dai": partial(
            recolectar_dai,
            año=año,
            url="https://www.consejotransparencia.cl/wp-content/uploads/2026/10/BB.DD_DAI_2024.xlsx",
        )
        if año == 2024
        else partial(
            _publicacion_ausente, motivo="No hay una base DAI configurada para ese año."
        ),
    }


URLS_CPLT = {
    2024: "https://www.consejotransparencia.cl/wp-content/uploads/2025/06/Informe-Fiscalizacion-TA-Sector-Municipal-Proceso-2024.pdf",
    2025: "https://www.consejotransparencia.cl/wp-content/uploads/fiscalizacion_ta/2026/03/Informe-Municipalidades-2025.pdf",
}

URLS_CORFO = {
    2023: "https://www.datainnovacion.cl/sources/html/calls/consolidado_2023.html",
}
