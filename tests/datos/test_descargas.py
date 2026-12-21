"""Verificar estados de fuentes y procedencia de descargas sin acceso a la red."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from datetime import UTC, datetime
from email.message import Message
from functools import partial
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request
from urllib.response import addinfourl

import pytest

from recoleccion_datos import recoleccion
from recoleccion_datos.infraestructura import _archivos
from recoleccion_datos.infraestructura.configuracion import recolectores
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    FuenteAusente,
    Observacion,
    guardar_observaciones,
)

# isort: split

# isort: split

# isort: split


@pytest.fixture
def red_simulada(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes | int]:
    """Responder con bytes o códigos HTTP y eliminar esperas entre intentos."""
    recursos: dict[str, bytes | int] = {}

    def abrir(peticion: Request, timeout: float) -> addinfourl:
        """Entregar una respuesta HTTP local para el recurso solicitado."""
        contenido = recursos[peticion.full_url]
        encabezados = Message()
        if isinstance(contenido, int):
            raise HTTPError(peticion.full_url, contenido, "Simulado", encabezados, None)

        encabezados["Content-Length"] = str(len(contenido))
        return addinfourl(io.BytesIO(contenido), encabezados, peticion.full_url)

    monkeypatch.setattr(_archivos, "urlopen", abrir)
    monkeypatch.setattr(_archivos.time, "sleep", lambda segundos: None)
    return recursos


def test_huellas_corresponden_a_cada_recurso_descargado(
    tmp_path: Path, red_simulada: dict[str, bytes | int]
) -> None:
    """Comprobar el hash independiente, tamaño y fecha de dos descargas completas."""
    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path / "tablas",
        directorio_cache=tmp_path / "cache",
    )
    contenidos = (b"abc", b"otro recurso\n" * 100000)

    inicio = datetime.now(UTC)
    for indice, contenido in enumerate(contenidos):
        url = f"https://example.org/{indice}"
        red_simulada[url] = contenido

        destino = _archivos.descargar_archivo(url, f"{indice}.bin", configuracion)

        assert destino.read_bytes() == contenido

        ficha = configuracion.descargas[indice]
        assert ficha["url"] == url and ficha["archivo"] == destino.name
        assert ficha["sha256"] == hashlib.sha256(contenido).hexdigest()
        assert ficha["tamaño_bytes"] == len(contenido)

        fecha = datetime.fromisoformat(str(ficha["fecha_descarga_utc"]))
        assert fecha.utcoffset() == UTC.utcoffset(fecha)
        assert inicio <= fecha <= datetime.now(UTC)

    otra = ConfiguracionFuente(
        directorio_salida=tmp_path / "otras_tablas",
        directorio_cache=tmp_path / "otra_cache",
    )

    assert otra.descargas == []


@pytest.mark.parametrize(
    ("caso", "estado"),
    [
        ("disponible", "disponible"),
        ("no_configurada", "ausente"),
        ("http404", "ausente"),
        ("http500", "error"),
        ("otro_año", "ausente"),
        ("sin_observaciones", "ausente"),
        ("lectura", "error"),
        ("programacion", "error"),
    ],
)
def test_estado_y_huellas_se_publican_aun_si_falla_la_fuente(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    red_simulada: dict[str, bytes | int],
    caso: str,
    estado: str,
) -> None:
    """Separar ausencias y errores, continuar y publicar las descargas ya completadas."""
    url = "https://example.org/recurso"
    red_simulada[url] = {"http404": 404, "http500": 500}.get(caso, b"abc")

    def recolectar(configuracion: ConfiguracionFuente, fallar: bool) -> Path:
        """Descargar y producir una tabla o el fallo elegido para la primera fuente."""
        if fallar and caso == "no_configurada":
            raise FuenteAusente("Publicación no configurada.")

        if fallar:
            _archivos.descargar_archivo(url, "recurso.bin", configuracion)

            if caso == "lectura":
                json.loads("contenido inválido")

            if caso == "programacion":
                raise RuntimeError("Fallo inesperado.")

        registros = [
            Observacion(
                territorio="Iquique",
                codigo="01101",
                variable="Prueba",
                valor=1,
                año=2023 if fallar and caso == "otro_año" else 2024,
                periodo="2023" if fallar and caso == "otro_año" else "2024",
                identificador="prueba",
                unidad="personas",
                fuente="Simulada",
                url=url,
            )
        ]

        return guardar_observaciones(
            [] if fallar and caso == "sin_observaciones" else registros,
            configuracion,
        )

    monkeypatch.setattr(recoleccion, "RAIZ", tmp_path)
    monkeypatch.setattr(
        recoleccion,
        "recolectores",
        lambda año: {
            "simulada": partial(recolectar, fallar=True),
            "siguiente": partial(recolectar, fallar=False),
        },
    )

    with caplog.at_level(logging.INFO):
        matriz = recoleccion.recolectar_datos(2024)

    resultado = json.loads(matriz.with_name("configuracion.json").read_text("utf-8"))
    ficha = resultado["fuentes"]["simulada"]

    assert ficha["estado"] == estado
    assert resultado["fuentes"]["siguiente"]["estado"] == "disponible"

    if estado != "disponible":
        assert ficha["motivo"]
        assert f"simulada: {estado}" in caplog.text

    if caso in ("no_configurada", "http404", "http500"):
        assert ficha["descargas"] == []
    else:
        assert ficha["descargas"][0]["sha256"] == (
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
        assert ficha["descargas"][0]["tamaño_bytes"] == 3
        assert ficha["descargas"][0]["fecha_descarga_utc"].endswith("+00:00")

    assert not (matriz.parent.parent / "recoleccion_2024_temp").exists()


@pytest.mark.parametrize("fuente", ["censo_2024", "cplt", "corfo", "senapred"])
def test_publicaciones_no_configuradas_notifican_ausencia(
    tmp_path: Path, fuente: str, configuracion_fuente: ConfiguracionFuente
) -> None:
    """Determinar la disponibilidad en la configuración o en el recolector correspondiente."""
    configuracion = configuracion_fuente

    with pytest.raises(FuenteAusente):
        recolectores(2016)[fuente](configuracion)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fallo", ["http", "incompleta"])
def test_descarga_fallida_no_reemplaza_recurso_ni_registra_huella(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    red_simulada: dict[str, bytes | int],
    fallo: str,
) -> None:
    """Excluir transferencias incompletas del registro y conservar el archivo previo."""
    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path, directorio_cache=tmp_path, reintentos=0
    )

    destino = tmp_path / "recurso.bin"
    destino.write_bytes(b"anterior")

    url = "https://example.org/recurso"
    red_simulada[url] = 404

    if fallo == "incompleta":

        def abrir(peticion: Request, timeout: float) -> addinfourl:
            """Simular una respuesta que termina antes del tamaño declarado."""
            encabezados = Message()
            encabezados["Content-Length"] = "10"
            return addinfourl(io.BytesIO(b"abc"), encabezados, peticion.full_url)

        monkeypatch.setattr(_archivos, "urlopen", abrir)

    with pytest.raises(OSError):
        _archivos.descargar_archivo(url, destino.name, configuracion)

    assert destino.read_bytes() == b"anterior"
    assert configuracion.descargas == []
    assert list(tmp_path.iterdir()) == [destino]
