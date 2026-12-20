"""Extraer adjudicaciones comunales de los informes publicados por InnovaChile CORFO."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

from ..infraestructura._archivos import descargar_archivo
from ..infraestructura.observaciones import (
    ConfiguracionFuente,
    FuenteAusente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)


class _MapaComunal(HTMLParser):
    """Leer las series comunales del informe sin utilizar sus totales regionales."""

    def __init__(self) -> None:
        """Preparar la lectura de gráficos JSON incrustados en el documento."""
        super().__init__()
        self.en_json = False
        self.partes: list[str] = []
        self.comunas: dict[str, dict[str, object]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Reconocer los gráficos con datos estructurados del informe."""
        if tag == "script" and dict(attrs).get("type") == "application/json":
            self.en_json = True
            self.partes = []

    def handle_data(self, data: str) -> None:
        """Acumular exclusivamente el contenido del gráfico actual."""
        if self.en_json:
            self.partes.append(data)

    def handle_endtag(self, tag: str) -> None:
        """Conservar códigos, nombres y mediciones publicados en cada serie comunal."""
        if tag != "script" or not self.en_json:
            return

        self.en_json = False
        grafico = json.loads("".join(self.partes))
        series = grafico.get("x", {}).get("hc_opts", {}).get("series", [])
        for serie in series:
            if serie.get("name") != "region_provincia_y_comuna_beneficiario_a_comuna":
                continue

            for fila in serie["data"]:
                codigo = str(fila["codigo_comuna"])
                anterior = self.comunas.get(codigo)
                if anterior is not None and anterior != fila:
                    raise ValueError(
                        f"CORFO publica datos comunales contradictorios: {codigo}."
                    )

                self.comunas[codigo] = fila


def convertir_adjudicaciones(archivo: Path, url: str, año: int) -> list[Observacion]:
    """
    Leer los conteos de proyectos por comuna del beneficiario del informe anual.

    Parameters
    ----------
    archivo : pathlib.Path
        Informe HTML con series comunales incrustadas.
    url : str
        URL del informe publicado por CORFO.
    año : int
        Año del informe, que debe coincidir con su título.

    Returns
    -------
    list of Observacion
        Proyectos adjudicados. Se conservan los ceros publicados y se omiten
        comunas ausentes. Un proyecto no equivale a una empresa beneficiaria única.
    """
    contenido = archivo.read_text(encoding="utf-8-sig")
    if f"Consolidado - {año}" not in contenido:
        raise ValueError(
            "El título del informe CORFO no corresponde al año solicitado."
        )

    lector = _MapaComunal()
    lector.feed(contenido)
    if not lector.comunas:
        raise ValueError(
            "El informe CORFO carece de series por comuna del beneficiario."
        )

    resultado = []
    for codigo, fila in sorted(lector.comunas.items()):
        valor = numero_publicado(fila["value"])
        if valor is not None and (valor < 0 or not valor.is_integer()):
            raise ValueError(
                "El número de proyectos CORFO debe ser entero y no negativo."
            )

        resultado.append(
            Observacion(
                territorio=str(fila["region_provincia_y_comuna_beneficiario_a_comuna"]),
                codigo=codigo,
                variable="Proyectos adjudicados por InnovaChile CORFO",
                valor=valor,
                año=año,
                periodo=str(año),
                identificador="corfo_proyectos_adjudicados",
                unidad="proyectos",
                fuente="CORFO, InnovaChile, resultados de convocatorias",
                url=url,
                url_institucion="https://www.datainnovacion.cl/convocatorias",
                descripcion=(
                    "Conteo del informe anual por comuna del beneficiario. "
                    "Cobertura de las convocatorias analizadas, sin equivalencia con "
                    "todas las adjudicaciones de CORFO, empresas únicas ni lugar de ejecución."
                ),
            )
        )

    return resultado


def recolectar_corfo(configuracion: ConfiguracionFuente, año: int, url: str) -> Path:
    """
    Descargar el informe anual con adjudicaciones comunales verificadas.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de descarga.
    año : int
        Año solicitado, sin sustituirlo por otra edición.
    url : str
        Informe anual verificado. Vacío registra la ausencia de publicación.

    Returns
    -------
    pathlib.Path
        Tabla comunal clasificada mediante el registro central.
    """
    if not url:
        raise FuenteAusente(f"No hay un informe comunal CORFO verificado para {año}.")

    archivo = descargar_archivo(url, "convocatorias.html", configuracion)
    return guardar_observaciones(
        convertir_adjudicaciones(archivo, url, año),
        configuracion,
        metadatos={
            "periodo": str(año),
            "unidad_territorial": "comuna del beneficiario",
            "limitaciones": [
                "La API regional no se distribuye entre comunas.",
                "Los conteos son proyectos de las convocatorias del informe, no empresas únicas.",
                "Solo se conservan ceros explícitos de las series publicadas.",
            ],
        },
        conjunto="corfo",
    )
