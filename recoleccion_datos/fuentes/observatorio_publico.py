"""Obtener indicadores comunales publicados mediante la API de Observatorio Público."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)
from recoleccion_datos.preparacion.clasificacion import (
    cargar_clasificaciones,
    cargar_excepciones_temporales,
    identificadores_fuente,
)
from recoleccion_datos.preparacion.periodos import (
    ExcepcionesTemporales,
    periodo_admitido,
)


def _observaciones(
    catalogo: dict[str, Any],
    seleccion: tuple[str, ...],
    configuracion: ConfiguracionFuente,
    url_base: str,
    año: int,
    excepciones: ExcepcionesTemporales | None = None,
) -> Iterator[Observacion]:
    """Leer períodos comunales pertinentes y alternativas expresamente declaradas."""
    publicados = {entrada["id"]: entrada for entrada in catalogo["indicadores"]}
    faltantes = set(seleccion) - publicados.keys()
    if faltantes:
        raise ValueError(f"Indicadores ausentes del catálogo: {sorted(faltantes)}")

    for identificador in seleccion:
        if publicados[identificador]["alcance"] != "comuna":
            raise ValueError("El indicador seleccionado carece de alcance comunal.")

        url = f"{url_base.rstrip('/')}/indicadores/{quote(identificador, safe='')}.json"
        archivo = descargar_archivo(url, f"{identificador}.json", configuracion)
        recurso = json.loads(archivo.read_text(encoding="utf-8"))
        if (
            recurso.get("generado") != catalogo["generado"]
            or recurso["indicador"]["id"] != identificador
        ):
            raise ValueError(
                "La publicación de Observatorio cambió durante la descarga."
            )

        indicador = publicados[identificador] | recurso["indicador"]
        fuente = recurso.get("fuente") or {}
        advertencias = indicador.get("advertencias") or []
        for registro in recurso["valores"]:
            periodo = str(registro["periodo"])
            if registro["nivel"] != "comuna" or not periodo_admitido(
                periodo, año, f"observatorio_publico:{identificador}", excepciones or {}
            ):
                continue

            notas = [*advertencias]
            if registro.get("nota"):
                notas.append(registro["nota"])

            if registro.get("dudoso"):
                notas.append("La fuente marca el dato como dudoso.")

            yield Observacion(
                territorio=registro["territorio"],
                codigo=registro["codigo"],
                variable=indicador.get("nombre") or "NaN",
                nombre_base=indicador.get("nombre"),
                descripcion_base=indicador.get("descripcion"),
                identificador=identificador,
                valor=numero_publicado(registro["valor"]),
                año=int(periodo[:4]),
                periodo=periodo,
                unidad=indicador.get("unidad") or "NaN",
                fuente=fuente.get("nombre")
                or fuente.get("institucion")
                or "Observatorio Público",
                url=url,
                url_institucion=fuente.get("url"),
                descripcion=indicador.get("descripcion"),
                tema=indicador.get("tema"),
                estado=registro.get("estado") or "sin_estado_publicado",
                limite_inferior=numero_publicado(registro.get("limite_inferior")),
                limite_superior=numero_publicado(registro.get("limite_superior")),
                notas=" ".join(notas) or None,
            )


def recolectar_observatorio_actualizado(
    configuracion: ConfiguracionFuente, url_base: str, año: int
) -> Path:
    """
    Descargar la selección manual de indicadores para un único año de estudio.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas temporales y registro manual.
    url_base : str
        URL de la API de indicadores.
    año : int
        Año de referencia. También se conservan los períodos alternativos
        declarados, cuya prioridad se resuelve durante la preparación anual.

    Returns
    -------
    pathlib.Path
        Tabla temporal de indicadores con procedencia e intervalos publicados.
    """
    registro = cargar_clasificaciones(configuracion.archivo_clasificacion)
    # Las climatologías ARClim carecen de un año observado para la recolección anual
    seleccion = tuple(
        i
        for i in identificadores_fuente(registro, "observatorio_publico")
        if not i.startswith(("casen_", "arclim_"))
    )
    archivo = descargar_archivo(
        f"{url_base.rstrip('/')}/indicadores.json", "catalogo.json", configuracion
    )
    catalogo = json.loads(archivo.read_text(encoding="utf-8"))
    return guardar_observaciones(
        _observaciones(
            catalogo,
            seleccion,
            configuracion,
            url_base,
            año,
            cargar_excepciones_temporales(configuracion.archivo_clasificacion),
        ),
        configuracion,
        conjunto="observatorio_publico",
    )
