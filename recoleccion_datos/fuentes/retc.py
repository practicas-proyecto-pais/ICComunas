"""Extraer emisiones y residuos comunales desde el catálogo abierto del RETC."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from openpyxl import load_workbook

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    FuenteAusente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)

DESCRIPCIONES = {
    "emisiones": (
        "Masa anual emitida por fuentes puntuales de la comuna del "
        "establecimiento, por contaminante y origen del dato."
    ),
    "residuos": (
        "Masa anual de residuos municipales por comuna generadora, "
        "tratamiento y origen del dato."
    ),
}


def _recurso(
    configuracion: ConfiguracionFuente, url_api: str, conjunto: str, año: int
) -> tuple[Path, str]:
    """Descargar el único recurso XLSX del catálogo RETC correspondiente al año solicitado."""
    url = f"{url_api.rstrip('/')}/package_show?id={quote(conjunto)}"
    catalogo = descargar_archivo(url, f"catalogo_{conjunto}.json", configuracion)
    respuesta = json.loads(catalogo.read_text(encoding="utf-8"))
    if respuesta.get("success") is not True:
        raise ValueError(f"Falló el catálogo RETC: {conjunto}")

    recursos = [
        recurso
        for recurso in respuesta["result"]["resources"]
        if re.search(rf"\b{año}\b", recurso["name"])
        and recurso["format"].upper() == "XLSX"
    ]
    if not recursos:
        raise FuenteAusente(f"No hay un XLSX en {conjunto} para {año}.")

    if len(recursos) != 1:
        raise ValueError(f"No hay un XLSX único en {conjunto} para {año}.")

    url_archivo = recursos[0]["url"]

    return descargar_archivo(
        url_archivo, f"{conjunto}_{año}.xlsx", configuracion
    ), url_archivo


def _filas_excel(archivo: Path, columnas: set[str]) -> Iterator[dict[str, Any]]:
    """Recorrer las filas de la primera hoja con los encabezados requeridos."""
    libro = load_workbook(archivo, read_only=True, data_only=True)

    try:
        for hoja in libro:
            filas = hoja.iter_rows(values_only=True)
            encabezados = tuple(str(celda) for celda in next(filas))
            if columnas.issubset(encabezados):
                for fila in filas:
                    if any(celda is not None for celda in fila):
                        yield dict(zip(encabezados, fila, strict=True))

                return

        raise ValueError(f"Ninguna hoja contiene los encabezados esperados: {columnas}")
    finally:
        libro.close()


def _columnas_retc(tipo: str) -> tuple[str, set[str]]:
    """Definir el campo numérico y las columnas requeridas para la tabla solicitada."""
    campo = "emision_retc" if tipo == "emisiones" else "cantidad_toneladas"
    requeridas = {"año", "comuna", "codigo_unico_territorial", campo}
    requeridas.update(
        {"contaminante", "contaminante_id", "origen_data"}
        if tipo == "emisiones"
        else {"tipo_dato", "tratamiento_n1_name"}
    )

    return campo, requeridas


def convertir_retc(archivo: Path, url: str, año: int, tipo: str) -> list[Observacion]:
    """
    Agregar registros de una fuente RETC conservando contaminante y origen.

    Parameters
    ----------
    archivo : pathlib.Path
        XLSX oficial con sus hojas de descripción y datos.
    url : str
        Dirección original de la publicación.
    año : int
        Año de referencia esperado.
    tipo : {'emisiones', 'residuos'}
        Campo y clasificación que se conservan en la agregación.

    Returns
    -------
    list of Observacion
        Totales por comuna y clasificación, sin completar comunas ausentes.
    """
    if tipo not in ("emisiones", "residuos"):
        raise ValueError("tipo debe ser emisiones o residuos.")

    campo, requeridas = _columnas_retc(tipo)

    totales: dict[tuple[str, str, str, str], list[float | None]] = defaultdict(list)
    nombres: dict[str, str] = {}
    etiquetas: dict[str, str | None] = {}
    rotulos: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)

    for fila in _filas_excel(archivo, requeridas):
        if int(fila["año"]) != año:
            raise ValueError("El archivo RETC contiene un año distinto del solicitado.")

        if fila["codigo_unico_territorial"] is None:
            raise ValueError("Falta el CUT del establecimiento generador.")

        codigo = str(int(fila["codigo_unico_territorial"])).zfill(5)
        nombres[codigo] = str(fila["comuna"])
        clase = str(
            fila["contaminante_id"]
            if tipo == "emisiones"
            else fila["tratamiento_n1_name"]
        )
        origen = str(fila["origen_data"] if tipo == "emisiones" else fila["tipo_dato"])
        rotulo = fila["contaminante" if tipo == "emisiones" else "tratamiento_n1_name"]
        # Conservamos el método de reporte como parte de la clave de agregación
        clave = (codigo, clase, origen, str(año))
        etiquetas[clase] = rotulo
        if rotulo is not None and str(rotulo).strip():
            rotulos[clave].add(str(rotulo))
        totales[clave].append(numero_publicado(fila[campo]))

    observaciones: list[Observacion] = []

    for clave, valores in sorted(totales.items()):
        codigo, clase, origen, periodo = clave
        textos = rotulos[clave]
        valor = (
            None
            if None in valores
            else sum(item for item in valores if item is not None)
        )
        identificador = re.sub(r"\W+", "_", f"retc_{tipo}_{clase}_{origen}").lower()
        observaciones.append(
            Observacion(
                territorio=nombres[codigo],
                codigo=codigo,
                variable=f"{tipo.capitalize()}: {etiquetas[clase]} ({origen})",
                nombre_base=next(iter(textos)) if len(textos) == 1 else None,
                valor=valor,
                año=año,
                periodo=periodo,
                identificador=identificador,
                unidad="toneladas" if tipo == "residuos" else "NaN",
                fuente="MMA, RETC",
                url=url,
                estado=f"agregado_fuente_{origen}",
                descripcion=DESCRIPCIONES[tipo],
            )
        )

    return observaciones


def recolectar_retc(
    configuracion: ConfiguracionFuente,
    url_api: str,
    año: int,
) -> tuple[Path, Path]:
    """
    Descargar emisiones puntuales y residuos municipales en salidas separadas.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de red.
    url_api : str
        API CKAN del portal oficial del RETC, terminada en /api/3/action.
    año : int
        Año de las emisiones y los residuos solicitados.

    Returns
    -------
    tuple of pathlib.Path
        CSV de emisiones por contaminante y CSV de residuos por tratamiento.
    """
    resultados: list[Path] = []
    fuentes = (
        ("emisiones-al-aire-de-fuente-puntuales", "emisiones"),
        ("generacion-municipal-de-residuos-no-peligrosos", "residuos"),
    )

    for conjunto, tipo in fuentes:
        archivo, url = _recurso(configuracion, url_api, conjunto, año)
        resultados.append(
            guardar_observaciones(
                convertir_retc(archivo, url, año, tipo),
                configuracion,
                tipo,
                {
                    "limitaciones": [
                        "Residuos: comuna del generador, sin usar la comuna del destinatario.",
                        "Los declarados y los diferentes estimados no se mezclan.",
                        (
                            "Según el portal del RETC (https://datosretc.mma.gob.cl/), "
                            "las emisiones se expresan en toneladas anuales. "
                            "La tabla de origen no explicita la unidad."
                        ),
                        "Emisiones puntuales no representan todas las emisiones comunales ni concentraciones ambientales.",
                    ],
                },
                conjunto=f"retc/{tipo}",
            )
        )

    return resultados[0], resultados[1]
