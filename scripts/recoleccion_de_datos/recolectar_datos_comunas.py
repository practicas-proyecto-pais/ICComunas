"""Ejecutar la descarga comunal y su conversión a CSV con una sola configuración."""

from __future__ import annotations

import logging
from pathlib import Path

from _convertir_datos_comunas import (
    convertir_datos_comunas,
)
from _descargar_datos_comunas import (
    ConfiguracionDescarga,
    descargar_datos_comunas,
)


def recolectar_datos_comunas(
    configuracion: ConfiguracionDescarga,
    archivo_csv: Path,
    años_csv: tuple[int, ...],
) -> Path:
    """
    Descargar el JSON comunal y convertirlo al CSV de los años seleccionados.

    Parameters
    ----------
    configuracion : ConfiguracionDescarga
        Selección territorial y temporal, rutas y parámetros de la descarga.
    archivo_csv : pathlib.Path
        Ruta del CSV de destino.
    años_csv : tuple of int
        Años del JSON descargado que se exportarán al CSV.

    Returns
    -------
    pathlib.Path
        Ruta del CSV generado.
    """
    archivo_json = descargar_datos_comunas(configuracion)
    return convertir_datos_comunas(archivo_json, archivo_csv, años_csv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )

    raiz = Path(__file__).resolve().parents[2]
    años = (2024,)
    archivo_csv = (
        raiz / "data" / "observatorio_publico" / "externos_observatorio_publico.csv"
    )

    configuracion = ConfiguracionDescarga(
        archivo_salida=raiz / "data" / "observatorio_publico" / "datos_comunas.json",
        años=años,
        codigos_comunas=None,
        espera_media=1.0,
        espera_varianza=0.5,
        tiempo_limite=60.0,
        max_reintentos=4,
        espera_reintento=5.0,
        semilla=None,
        directorio_cache=raiz / "data" / "observatorio_publico" / "cache",
        año_periodos_compuestos="inicio",
        url_api="https://observatoriopublico.cl/api/v1/",
    )

    recolectar_datos_comunas(configuracion, archivo_csv, años)
