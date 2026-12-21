"""Descargar un estudio anual y entregar su matriz, configuración y perfil comunal."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import partial
from itertools import chain
from pathlib import Path
from typing import cast
from urllib.error import HTTPError

if __name__ == "__main__" and not __package__:
    # La ejecución directa del editor utiliza la misma CLI que la entrada de raíz
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from recoleccion_datos.__main__ import main

    raise SystemExit(main())

from .infraestructura._archivos import guardar_json
from .infraestructura.configuracion import PREPARADORES_INDICADORES, recolectores
from .infraestructura.observaciones import (
    COLUMNAS,
    ConfiguracionFuente,
    FuenteAusente,
    conjunto_de_datos,
)
from .preparacion.clasificacion import (
    ARCHIVO_CLASIFICACION,
    Clasificaciones,
    cargar_clasificaciones,
    cargar_registro,
    clave_variable,
    completar_metadatos,
    enriquecer_registro,
)
from .preparacion.matrices import construir_matriz_icc, guardar_matrices
from .preparacion.perfil_comunal import construir_perfil
from .preparacion.periodos import (
    ExcepcionesTemporales,
    años_para_fuente,
    periodo_admitido,
    seleccionar_periodos,
)
from .preparacion.territorios import CatalogoComunas

RAIZ = Path(__file__).resolve().parents[1]
DATOS_ICC = Path(__file__).parent / "datos_icc"
logger = logging.getLogger(__name__)


def _leer_fuente(
    rutas: Path | tuple[Path, Path],
    año: int,
    catalogo: CatalogoComunas,
    excepciones: ExcepcionesTemporales | None = None,
) -> list[dict[str, str]]:
    """Seleccionar los períodos pertinentes y añadir la identificación territorial común."""
    archivos = (rutas,) if isinstance(rutas, Path) else rutas
    filas: list[dict[str, str]] = []
    claves: set[tuple[str, str, str]] = set()
    for archivo in archivos:
        conjunto = conjunto_de_datos(archivo)
        with archivo.open(encoding="utf-8-sig", newline="") as contenido:
            for original in csv.DictReader(contenido):
                identidad = clave_variable(conjunto, original["ID Indicador"])
                if not periodo_admitido(
                    original["Periodo"], año, identidad, excepciones or {}
                ):
                    continue

                fila = {campo: original.get(campo) or "NaN" for campo in COLUMNAS}
                ficha = catalogo.homologar(
                    conjunto,
                    fila["Unidad Territorial"],
                    fila["Código CUT"],
                    fila["Nivel Territorial"],
                )
                fila.update(ficha)
                clave = (
                    identidad,
                    fila["CUT homologado"]
                    if fila["CUT homologado"] != "NaN"
                    else fila["Unidad Territorial"],
                    fila["Periodo"],
                )
                if clave in claves:
                    raise ValueError(f"Observación duplicada: {clave}")

                claves.add(clave)
                fila.update(
                    {"ID Clasificación": identidad, "Conjunto de datos": conjunto}
                )
                filas.append(fila)

    return filas


def _plan_fuentes(
    año: int, excepciones: ExcepcionesTemporales
) -> list[tuple[str, str, partial[Path] | partial[tuple[Path, Path]]]]:
    """Programar las fuentes principales y las descargas auxiliares expresamente declaradas."""
    principales = recolectores(año)
    plan = [(nombre, nombre, recolectar) for nombre, recolectar in principales.items()]
    adicionales = {
        ficha["año_admitido"]
        for ficha in excepciones.values()
        if ficha["año_estudio"] == año
    }
    for admitido in sorted(adicionales):
        for nombre, recolectar in recolectores(admitido).items():
            fuente = clave_variable(nombre, "_").split(":", 1)[0]
            if nombre not in (
                "sii",
                "observatorio_publico",
            ) and admitido in años_para_fuente(año, excepciones, fuente):
                plan.append((f"{nombre}__{admitido}", nombre, recolectar))

    return plan


def _unir_fuente(
    reunidas: dict[tuple[str, str, str], dict[str, str]], nuevas: list[dict[str, str]]
) -> None:
    """Evitar duplicados idénticos entre descargas y rechazar observaciones contradictorias."""
    cambios = {}
    for fila in nuevas:
        territorio = (
            fila["CUT homologado"]
            if fila["CUT homologado"] != "NaN"
            else fila["Unidad Territorial"]
        )
        clave = fila["ID Clasificación"], territorio, fila["Periodo"]
        if clave in reunidas and reunidas[clave] != fila:
            raise ValueError(f"Observaciones contradictorias entre descargas: {clave}.")

        cambios[clave] = fila

    reunidas.update(cambios)


def _descargar_fuentes(
    año: int,
    temporal: Path,
    copia: Path,
    catalogo: CatalogoComunas,
    excepciones: ExcepcionesTemporales | None = None,
) -> tuple[list[dict[str, str]], dict[str, dict[str, object]]]:
    """Reunir fuentes independientes y registrar sus parámetros, resultados y ausencias."""
    reunidas: dict[tuple[str, str, str], dict[str, str]] = {}
    fuentes: dict[str, dict[str, object]] = {}
    for etiqueta, nombre, recolectar in _plan_fuentes(año, excepciones or {}):
        logger.info("Descargando %s para el estudio %s", etiqueta, año)
        configuracion_fuente = ConfiguracionFuente(
            directorio_salida=temporal / "tablas" / etiqueta / nombre
            if etiqueta != nombre
            else temporal / "tablas" / nombre,
            directorio_cache=temporal / "descargas" / nombre,
            archivo_clasificacion=copia,
        )
        ficha: dict[str, object] = {
            "parametros": recolectar.keywords,
            "descargas": configuracion_fuente.descargas,
        }
        try:
            rutas = recolectar(configuracion_fuente)
            nuevas = _leer_fuente(rutas, año, catalogo, excepciones)
            ficha["detalles"] = [
                json.loads(archivo.read_text(encoding="utf-8"))
                for archivo in configuracion_fuente.directorio_salida.glob(
                    "*.metadatos.json"
                )
            ]
            ficha["observaciones"] = len(nuevas)
            if not nuevas:
                raise FuenteAusente("Sin datos para el año solicitado.")

            ficha["estado"] = "disponible"
            _unir_fuente(reunidas, nuevas)
            logger.info("%s: %s observaciones pertinentes", nombre, len(nuevas))
        except Exception as error:
            ausente = isinstance(error, FuenteAusente) or (
                isinstance(error, HTTPError) and error.code == 404
            )
            estado = "ausente" if ausente else "error"
            ficha.update(estado=estado, motivo=str(error))
            logger.log(
                logging.WARNING if ausente else logging.ERROR,
                "%s: %s (%s)",
                nombre,
                estado,
                error,
                exc_info=not ausente,
            )

        fuentes[etiqueta] = ficha

    return list(reunidas.values()), fuentes


def _preparar_indicadores(
    filas: list[dict[str, str]],
    archivo: Path,
    año: int,
    excepciones: ExcepcionesTemporales,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, object]]]:
    """Calcular derivados con todos sus insumos antes de elegir el período principal."""
    clasificaciones = cargar_clasificaciones(archivo)
    for preparar in PREPARADORES_INDICADORES:
        filas.extend(preparar(filas, clasificaciones))

    return seleccionar_periodos(filas, año, excepciones)


def _metadatos_fuentes(temporal: Path) -> Iterator[dict[str, str]]:
    """Leer textos de tablas de observaciones, omitiendo catálogos y conteos auxiliares."""
    for ruta in sorted((temporal / "tablas").rglob("*.csv")):
        conjunto = conjunto_de_datos(ruta)
        with ruta.open(encoding="utf-8-sig", newline="") as archivo:
            lector = csv.DictReader(archivo)
            if not {"ID Indicador", "Variable", "Descripción"}.issubset(
                lector.fieldnames or []
            ):
                continue

            for fila in lector:
                yield {
                    "ID Clasificación": clave_variable(conjunto, fila["ID Indicador"]),
                    "Variable": fila["Variable"],
                    "Descripción": fila["Descripción"],
                }


def _publicar_resultados(
    preparado: Path,
    destino: Path,
    temporal: Path,
    registro: dict[str, object],
    original: bytes,
) -> None:
    """Publicar la extracción y sus metadatos completados preservando el estado ante fallos."""
    actualizado = temporal / "clasificacion_actualizada.json"
    cambio_registro = registro != json.loads(original)
    if cambio_registro:
        guardar_json(actualizado, registro)

    if ARCHIVO_CLASIFICACION.read_bytes() != original:
        raise RuntimeError(
            "La clasificación cambió durante la recolección. Repita el estudio."
        )

    respaldo = temporal / "resultado_anterior"
    if destino.exists():
        destino.replace(respaldo)

    publicado = False
    try:
        preparado.replace(destino)
        publicado = True
        if cambio_registro:
            actualizado.replace(ARCHIVO_CLASIFICACION)
    except OSError:
        if publicado:
            destino.replace(preparado)

        if respaldo.exists():
            respaldo.replace(destino)

        raise


def recolectar_datos(año: int) -> Path:
    """
    Reemplazar los resultados de un año usando todas las fuentes configuradas.

    Parameters
    ----------
    año : int
        Año del estudio. Se incluyen los períodos que coinciden con ese año
        o lo contienen. Si un indicador carece de observaciones de esos
        períodos, se admite el año adyacente declarado en excepciones_temporales.

    Returns
    -------
    pathlib.Path
        Entrada del ICC en data/extracciones/{año}/matriz_icc.csv. Los fallos de fuentes
        quedan registrados en configuracion.json y se continúa con las demás.

    Notes
    -----
    Las descargas y tablas de trabajo se guardan en recoleccion_{año}_temp.
    Se eliminan al finalizar. Ambas matrices conservan el período original.
    matriz_completa.csv también incluye el año de cada observación, que en
    SENAPRED corresponde al año de aplicación de la encuesta en la comuna.
    Al publicar, se guardan en clasificacion_variables.json los nombres y
    descripciones que se hayan completado a partir de las fuentes.
    """
    if isinstance(año, bool) or not isinstance(año, int) or not 1 <= año <= 9999:
        raise ValueError("Indique un año entero entre 1 y 9999.")

    base = RAIZ / "data/extracciones"
    temporal = base / f"recoleccion_{año}_temp"
    destino = base / str(año)
    if any(
        not ruta.resolve().is_relative_to(base.resolve())
        for ruta in (temporal, destino)
    ):
        raise ValueError(
            "Las rutas de salida deben permanecer dentro de data/extracciones."
        )

    if temporal.exists():
        raise FileExistsError(f"Hay una descarga pendiente en {temporal}.")

    original = ARCHIVO_CLASIFICACION.read_bytes()
    registro = cargar_registro(ARCHIVO_CLASIFICACION, exigir_metadatos=False)
    excepciones = cast(
        ExcepcionesTemporales, registro.get("excepciones_temporales", {})
    )
    catalogo = CatalogoComunas(DATOS_ICC)
    temporal.mkdir(parents=True, exist_ok=False)
    copia = temporal / "clasificacion_variables.json"
    guardar_json(copia, registro)
    configuracion: dict[str, object] = {
        "año": año,
        "fecha": datetime.now(UTC).isoformat(),
        "seleccion_temporal": "año exacto o rango inclusivo, con prioridad sobre las excepciones declaradas por indicador",
        "clasificacion": {},
        "datos_icc": {
            archivo.name: hashlib.sha256(archivo.read_bytes()).hexdigest()
            for archivo in DATOS_ICC.iterdir()
            if archivo.suffix in (".csv", ".json")
        },
        "fuentes": {},
    }
    try:
        filas, configuracion["fuentes"] = _descargar_fuentes(
            año, temporal, copia, catalogo, excepciones
        )
        filas, filas_para_icc, aplicadas = _preparar_indicadores(
            filas, copia, año, excepciones
        )
        configuracion["excepciones_temporales_aplicadas"] = aplicadas

        registro = completar_metadatos(
            registro, chain(_metadatos_fuentes(temporal), filas)
        )
        datos_comunales = cast(Clasificaciones, registro["datos_comunales"])
        datos, procedencia = construir_perfil(filas, datos_comunales, año)
        filas_icc, resumen_icc = construir_matriz_icc(
            filas_para_icc, clasificaciones=cast(Clasificaciones, registro["variables"])
        )
        configuracion["matriz_icc"] = resumen_icc
        configuracion["clasificacion"] = enriquecer_registro(registro, filas, filas_icc)
        logger.info(
            "Matriz ICC: %s observaciones, %s variables y %s exclusiones",
            len(filas_icc),
            resumen_icc["variables"],
            len(filas) - len(filas_icc),
        )
        configuracion["territorios"] = catalogo.resumen()
        configuracion["observaciones"] = len(filas)
        configuracion["referencia_territorial"] = "Diccionario del Censo 2024"
        preparado = temporal / "resultado"
        preparado.mkdir()
        guardar_json(preparado / "configuracion.json", configuracion)
        guardar_json(preparado / "datos_comunas.json", datos)
        guardar_json(preparado / "datos_comunas.procedencia.json", procedencia)
        guardar_matrices(preparado, filas, filas_icc)

        _publicar_resultados(preparado, destino, temporal, registro, original)
    finally:
        shutil.rmtree(temporal)

    logger.info("Estudio guardado en %s", destino)
    return destino / "matriz_icc.csv"
