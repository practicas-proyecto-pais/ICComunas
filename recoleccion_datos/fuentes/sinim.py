"""Extraer variables municipales del paquete SINIM distribuido por Observatorio Público."""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections.abc import Iterator
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)
from recoleccion_datos.preparacion.clasificacion import (
    cargar_clasificaciones,
    identificadores_fuente,
)


def _identificador(codigo: str) -> str:
    """Dar una clave estable a códigos SINIM que contienen espacios o puntuación."""
    return "sinim_base_" + re.sub(r"[^a-z0-9]+", "_", codigo.lower()).strip("_")


def _observaciones(
    comprimido: ZipFile,
    variables: dict[str, dict[str, str]],
    seleccion: tuple[str, ...],
    url: str,
) -> Iterator[Observacion]:
    """Emitir las variables SINIM seleccionadas, validando su codificación binaria."""
    with comprimido.open("valores.csv") as contenido:
        lector = csv.DictReader(TextIOWrapper(contenido, encoding="utf-8-sig"))

        for fila in lector:
            codigo = fila["codigo"]
            if codigo not in seleccion:
                continue

            variable = variables[codigo]
            valor = numero_publicado(fila["valor"])
            estado = (
                "territorio_distinto"
                if fila["territorio_distinto"] == "true"
                else "publicado"
            )
            if variable["unidad"] == "S-N" and valor not in (None, 0, 1):
                raise ValueError(f"Codificación binaria desconocida: {codigo}, {valor}")

            yield Observacion(
                territorio=fila["comuna"],
                codigo=fila["cut_comuna"],
                variable=variable.get("nombre") or "NaN",
                nombre_base=variable.get("nombre"),
                descripcion_base=variable.get("descripcion"),
                valor=valor,
                año=int(fila["anio"]),
                periodo=fila["anio"],
                identificador=_identificador(codigo),
                unidad=variable["unidad_nombre"],
                fuente="SINIM, SUBDERE, vía Observatorio Público",
                url=url,
                estado=estado,
                descripcion=variable.get("descripcion"),
            )


def recolectar_sinim_observatorio(
    configuracion: ConfiguracionFuente,
    url: str,
) -> Path:
    """
    Descargar el paquete SINIM y exportar una selección sin mezclarla con la API.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de red.
    url : str
        ZIP público del paquete SINIM, mediante un enlace estable o versionado.

    Returns
    -------
    pathlib.Path
        CSV de variables municipales con catálogo completo en un CSV separado.
    """
    clasificaciones = cargar_clasificaciones(configuracion.archivo_clasificacion)
    identificadores = identificadores_fuente(clasificaciones, "sinim_observatorio")
    if not identificadores:
        raise ValueError("El registro canónico no contiene variables SINIM.")

    archivo = descargar_archivo(url, "sinim.zip", configuracion)

    with ZipFile(archivo) as comprimido:
        with comprimido.open("variables.csv") as contenido:
            variables = {
                fila["codigo"]: fila
                for fila in csv.DictReader(
                    TextIOWrapper(contenido, encoding="utf-8-sig")
                )
            }

        # Resolvemos los IDs canónicos con los códigos publicados, sin inferir equivalencias
        por_identificador = {_identificador(codigo): codigo for codigo in variables}
        if len(por_identificador) != len(variables):
            raise ValueError("Los códigos SINIM generan identificadores ambiguos.")

        faltantes = set(identificadores) - por_identificador.keys()
        if faltantes:
            raise ValueError(f"Códigos SINIM ausentes: {faltantes}")

        seleccion = tuple(
            por_identificador[identificador] for identificador in identificadores
        )
        paquete = json.loads(comprimido.read("datapackage.json"))

        destino = guardar_observaciones(
            _observaciones(comprimido, variables, seleccion, url),
            configuracion,
            conjunto="sinim_observatorio",
            metadatos={
                "version": paquete["version"],
                "archivo_paquete": archivo.name,
                "url_paquete": url,
                "licencias": paquete["licenses"],
                "seleccion": seleccion,
                "variables_catalogo": len(variables),
                "limitaciones": [
                    "PLADECO acredita planificación formal, no una visión compartida percibida.",
                    "Los recursos de recuperación pueden responder a daños y no miden preparación por sí solos.",
                    "Se conservan los códigos binarios y los valores originales, incluidos años de actualización atípicos.",
                    "Los períodos informados no garantizan cobertura completa de cada variable.",
                ],
            },
        )

        for nombre in ("variables.csv", "LEEME.md", "LICENCIA.txt"):
            with (
                comprimido.open(nombre) as contenido,
                (configuracion.directorio_salida / nombre).open("wb") as salida,
            ):
                shutil.copyfileobj(contenido, salida)

    return destino
