"""Extraer transparencia activa e incumplimientos municipales de plazos desde el CPLT."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)


def _nombre_municipalidad(nombre: str) -> str:
    """Retirar prefijos administrativos sin cambiar la identidad territorial declarada."""
    patron = r"^(?:(?:I\.|Ilustre)\s+)?Municipalidad\s+de\s+"
    while re.match(patron, nombre, flags=re.IGNORECASE):
        nombre = re.sub(patron, "", nombre, count=1, flags=re.IGNORECASE).strip()

    return nombre


def convertir_dai(archivo: Path, año: int, url: str) -> list[Observacion]:
    """Leer las infracciones de plazo municipales del resumen oficial DAI 2024."""
    if año != 2024:
        raise ValueError(
            "La base DAI implementada corresponde a enero-septiembre de 2024."
        )

    tabla = pd.read_excel(archivo, sheet_name="TABLA RESUMEN", dtype=object).fillna("")
    observaciones = []
    codigos: set[str] = set()
    for fila in tabla.to_dict(orient="records"):
        codigo = str(fila["Cod_PT"]).strip()
        if re.fullmatch(r"MU\d+", codigo) is None:
            continue

        if codigo in codigos:
            raise ValueError(f"Código municipal DAI duplicado: {codigo}")

        codigos.add(codigo)
        nombre = _nombre_municipalidad(str(fila["Organismo"]).strip())
        total = numero_publicado(fila["N° total de SAI"])
        sin_respuesta = numero_publicado(fila["N° casos sin respuesta"])
        fuera_plazo = numero_publicado(fila["N° casos respuesta fuera de plazo"])
        conteos = (total, sin_respuesta, fuera_plazo)
        if any(v is not None and (v < 0 or not v.is_integer()) for v in conteos):
            raise ValueError(f"Conteo DAI inválido: {codigo}")

        valor = None
        if (
            total is not None
            and total > 0
            and sin_respuesta is not None
            and fuera_plazo is not None
        ):
            if sin_respuesta + fuera_plazo > total:
                raise ValueError(f"Infracciones DAI superiores al total: {codigo}")

            valor = 100 * (sin_respuesta + fuera_plazo) / total

        observaciones.append(
            Observacion(
                territorio=nombre,
                variable="Solicitudes de información con incumplimiento de plazo",
                valor=valor,
                año=año,
                periodo="2024-01-01/2024-09-30",
                identificador="cplt_dai_incumplimiento_plazo",
                unidad="porcentaje",
                fuente="Consejo para la Transparencia, fiscalización DAI 2024",
                url=url,
                nivel="municipalidad",
                estado="calculado" if valor is not None else "insumos_no_validos",
                descripcion="Porcentaje de solicitudes registradas con respuesta fuera de plazo o sin respuesta al vencimiento, sobre las solicitudes ingresadas al Portal entre enero y septiembre de 2024.",
                notas=f"Código del Portal: {codigo}. Solicitudes: {total}. Sin respuesta al vencimiento: {sin_respuesta}. Respuestas fuera de plazo: {fuera_plazo}. Hoja TABLA RESUMEN. El período cubre tres trimestres de 2024.",
            )
        )

    if not observaciones:
        raise ValueError("La base DAI no contiene filas municipales.")

    return observaciones


def recolectar_dai(configuracion: ConfiguracionFuente, url: str, año: int) -> Path:
    """Descargar la base de fiscalización DAI y conservar su período parcial explícito."""
    archivo = descargar_archivo(url, f"dai_{año}.xlsx", configuracion)
    return guardar_observaciones(
        convertir_dai(archivo, año, url),
        configuracion,
        conjunto="cplt_dai",
        metadatos={
            "periodo": "2024-01-01/2024-09-30",
            "limitaciones": [
                "El denominador corresponde a solicitudes ingresadas al Portal en tres trimestres.",
                "Las municipalidades fuera del Portal quedan sin observaciones.",
                "Las unidades municipales agrupadas se conservan sin desagregar.",
            ],
        },
    )


def extraer_puntajes(
    texto: str, año: int, url: str, cantidad_esperada: int
) -> list[Observacion]:
    """
    Extraer exclusivamente el anexo con el puntaje de cada municipalidad.

    Parameters
    ----------
    texto : str
        Texto del PDF obtenido mediante pdftotext -layout.
    año : int
        Año de la fiscalización, no el de publicación del PDF.
    url : str
        Dirección del informe.
    cantidad_esperada : int
        Número de municipalidades informado por el proceso.

    Returns
    -------
    list of Observacion
        Puntajes municipales de 0 a 100, sin duplicarlos entre comunas.
    """
    # Leemos puntajes individuales del anexo y excluimos la tabla comparativa del informe
    patron = r"^\s*(\d+)\s+Municipalidad de\s+(.+?)\s+(\d+(?:,\d+)?)%\s*$"
    encontrados = re.findall(patron, texto, flags=re.MULTILINE | re.IGNORECASE)
    posiciones = [int(posicion) for posicion, _, _ in encontrados]
    if posiciones != list(range(1, cantidad_esperada + 1)):
        raise ValueError("El anexo está incompleto o cambió de formato.")

    observaciones: list[Observacion] = []

    for _, nombre, puntaje in encontrados:
        valor = float(puntaje.replace(",", "."))
        if not 0 <= valor <= 100:
            raise ValueError(f"Puntaje fuera de escala: {nombre}")

        observaciones.append(
            Observacion(
                territorio=" ".join(nombre.split()),
                variable="Cumplimiento de Transparencia Activa",
                valor=valor,
                año=año,
                periodo=str(año),
                identificador="cplt_transparencia_activa",
                unidad="porcentaje",
                fuente="Consejo para la Transparencia",
                url=url,
                nivel="municipalidad",
                descripcion="Puntaje del Anexo 1 de la fiscalización municipal.",
            )
        )

    return observaciones


def recolectar_cplt(
    configuracion: ConfiguracionFuente,
    url: str,
    año: int,
    cantidad_esperada: int,
    ejecutable_pdftotext: str,
) -> Path:
    """
    Descargar el informe y convertir el anexo municipal a CSV largo.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de descarga.
    url : str
        PDF oficial del proceso de fiscalización.
    año : int
        Año de referencia de los puntajes.
    cantidad_esperada : int
        Cantidad de municipalidades que debe contener el anexo.
    ejecutable_pdftotext : str
        Ejecutable de Poppler o TeX Live disponible en el equipo.

    Returns
    -------
    pathlib.Path
        CSV municipal validado.
    """
    if shutil.which(ejecutable_pdftotext) is None:
        raise FileNotFoundError("Se requiere pdftotext de Poppler o TeX Live.")

    archivo = descargar_archivo(url, f"transparencia_{año}.pdf", configuracion)
    resultado = subprocess.run(
        [ejecutable_pdftotext, "-layout", str(archivo), "-"],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )

    observaciones = extraer_puntajes(resultado.stdout, año, url, cantidad_esperada)

    return guardar_observaciones(
        observaciones,
        configuracion,
        conjunto="cplt",
        metadatos={
            "limitaciones": [
                "El territorio es la municipalidad fiscalizada, no se inventa un CUT.",
                "Cabo de Hornos y Antártica conservan la unidad publicada por el CPLT.",
                "La fecha del PDF puede ser posterior al año de fiscalización.",
            ],
        },
    )
