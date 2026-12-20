"""Descargar archivos, verificar su integridad y guardar JSON de forma segura."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from recoleccion_datos.infraestructura.observaciones import (
        ConfiguracionFuente,
    )

logger = logging.getLogger(__name__)


def guardar_json(destino: Path, contenido: object, *, sangria: int | None = 2) -> Path:
    """
    Reemplazar un JSON después de escribirlo completamente.

    Parameters
    ----------
    destino : pathlib.Path
        Archivo de salida.
    contenido : object
        Estructura serializable, sin NaN numéricos.
    sangria : int or None, default=2
        Espacios por nivel. None conserva la escritura compacta de la caché.

    Returns
    -------
    pathlib.Path
        Archivo escrito.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destino.parent,
        delete=False,
    ) as archivo:
        temporal = Path(archivo.name)

        try:
            json.dump(
                contenido, archivo, ensure_ascii=False, indent=sangria, allow_nan=False
            )
        except BaseException:
            archivo.close()
            temporal.unlink(missing_ok=True)
            raise

    try:
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)

    return destino


def _descargar_intento(
    url: str, destino: Path, tiempo_limite: float
) -> dict[str, str | int]:
    """Descargar y calcular la huella sin reemplazar archivos con datos incompletos."""
    peticion = Request(url, headers={"User-Agent": "ICC-investigacion/1.0"})
    huella = hashlib.sha256()
    tamaño = 0

    with tempfile.NamedTemporaryFile(dir=destino.parent, delete=False) as archivo:
        temporal = Path(archivo.name)

        try:
            with urlopen(peticion, timeout=tiempo_limite) as respuesta:
                while bloque := respuesta.read(1024 * 1024):
                    archivo.write(bloque)
                    huella.update(bloque)
                    tamaño += len(bloque)

                esperado = respuesta.headers.get("Content-Length")
                if esperado and archivo.tell() != int(esperado):
                    raise OSError(
                        "La transferencia terminó antes de completar el archivo."
                    )
        except BaseException:
            archivo.close()
            temporal.unlink(missing_ok=True)
            raise

    try:
        if temporal.stat().st_size == 0:
            raise ValueError(f"La fuente entregó un archivo vacío: {url}")

        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)

    return {
        "url": url,
        "archivo": destino.name,
        "sha256": huella.hexdigest(),
        "tamaño_bytes": tamaño,
        "fecha_descarga_utc": datetime.now(UTC).isoformat(),
    }


def descargar_archivo(
    url: str, nombre: str, configuracion: ConfiguracionFuente
) -> Path:
    """
    Descargar un recurso en la carpeta temporal del estudio.

    Parameters
    ----------
    url : str
        Dirección pública del recurso.
    nombre : str
        Nombre simple del archivo en la caché de esta fuente.
    configuracion : ConfiguracionFuente
        Rutas y condiciones de red.

    Returns
    -------
    pathlib.Path
        Archivo temporal descargado. Su huella y fecha UTC quedan registradas
        en configuracion.descargas después de completar la transferencia.
    """
    if Path(nombre).name != nombre or nombre in ("", ".", ".."):
        raise ValueError("nombre debe ser un nombre de archivo sin directorios.")

    configuracion.directorio_cache.mkdir(parents=True, exist_ok=True)

    destino = configuracion.directorio_cache / nombre
    for intento in range(configuracion.reintentos + 1):
        try:
            time.sleep(configuracion.pausa)
            descarga = _descargar_intento(url, destino, configuracion.tiempo_limite)
            configuracion.descargas.append(descarga)

            logger.info("Descargado %s (%s bytes)", nombre, destino.stat().st_size)

            return destino
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            if (
                isinstance(error, HTTPError)
                and error.code not in (408, 429)
                and error.code < 500
            ):
                raise

            if intento == configuracion.reintentos:
                raise

            espera = 2.0**intento
            if isinstance(error, HTTPError):
                encabezado = error.headers.get("Retry-After", "")
                if encabezado.isdigit():
                    espera = max(espera, float(encabezado))

            time.sleep(espera)

    raise RuntimeError("No se completó la descarga.")


class _EnlacesHTML(HTMLParser):
    """Recopilar los destinos de enlace de una página oficial."""

    enlaces: list[str]

    def __init__(self) -> None:
        """Preparar el analizador HTML y la lista de enlaces encontrados."""
        super().__init__()
        self.enlaces = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """
        Recoger los destinos href de las etiquetas de enlace.

        Parameters
        ----------
        tag : str
            Etiqueta encontrada por HTMLParser.
        attrs : list of tuple
            Pares nombre y valor de sus atributos HTML.
        """
        if tag == "a":
            enlace = dict(attrs).get("href")
            if enlace:
                self.enlaces.append(enlace)


def buscar_enlaces(archivo: Path, url: str, patron: str) -> list[str]:
    """
    Extraer enlaces públicos que coinciden con una expresión regular.

    Parameters
    ----------
    archivo : pathlib.Path
        Copia HTML de la página oficial.
    url : str
        Dirección de la página para resolver rutas relativas.
    patron : str
        Expresión regular aplicada a las direcciones absolutas.

    Returns
    -------
    list of str
        Direcciones únicas en orden de publicación.
    """
    parser = _EnlacesHTML()
    parser.feed(archivo.read_text(encoding="utf-8", errors="replace"))

    return list(
        dict.fromkeys(
            urljoin(url, enlace.strip())
            for enlace in parser.enlaces
            if re.search(patron, urljoin(url, enlace.strip()), re.IGNORECASE)
        )
    )
