"""Formato común, validación y escritura de las observaciones de cada fuente."""

from __future__ import annotations

import csv
import math
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from recoleccion_datos.infraestructura._archivos import guardar_json
from recoleccion_datos.preparacion.clasificacion import (
    ARCHIVO_CLASIFICACION,
    CAMPOS_ANOTACIONES,
    CAMPOS_BASE,
    Clasificaciones,
    anotaciones_csv,
    cargar_clasificaciones,
    texto_base,
)

COLUMNAS_DATOS = (
    "Unidad Territorial",
    "Variable",
    "Subsistema",
    "Valor",
    "Sentido",
    "Categoría",
    "Descripción",
    *CAMPOS_BASE,
    "Año",
    "Periodo",
    "ID Indicador",
    "Unidad",
    "Fuente",
    "Estado",
    "Código CUT",
    "Nivel Territorial",
    "URL Fuente",
    "Tema de la fuente",
    "URL Institución",
    "Límite inferior",
    "Límite superior",
    "Notas",
)
COLUMNAS = (*COLUMNAS_DATOS, *CAMPOS_ANOTACIONES)


class FuenteAusente(ValueError):
    """Indicar una publicación no disponible o sin observaciones para el año."""


@dataclass(frozen=True, kw_only=True)
class ConfiguracionFuente:
    """
    Rutas y condiciones de consulta de una fuente independiente.

    Parameters
    ----------
    directorio_salida : pathlib.Path
        Carpeta temporal de la tabla de cada fuente.
    directorio_cache : pathlib.Path
        Carpeta temporal de los archivos descargados.
    tiempo_limite : float, default=120.0
        Tiempo máximo sin respuesta de una operación de red, en segundos.
    reintentos : int, default=3
        Número de reintentos de errores transitorios.
    pausa : float, default=1.0
        Espera entre descargas, en segundos.
    archivo_clasificacion : pathlib.Path or None, default=ARCHIVO_CLASIFICACION
        Registro ICC compartido. None permite exportar solo metadatos de la fuente.

    Attributes
    ----------
    descargas : list of dict
        Recursos descargados en esta ejecución, con URL, nombre, SHA-256,
        tamaño en bytes y fecha UTC. Incluye descargas anteriores a un fallo.
    """

    directorio_salida: Path
    directorio_cache: Path
    tiempo_limite: float = 120.0
    reintentos: int = 3
    pausa: float = 1.0
    archivo_clasificacion: Path | None = ARCHIVO_CLASIFICACION
    descargas: list[dict[str, str | int]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validar los tiempos de espera y la cantidad de reintentos de red."""
        if not math.isfinite(self.tiempo_limite) or self.tiempo_limite <= 0:
            raise ValueError("tiempo_limite debe ser finito y positivo.")

        if not math.isfinite(self.pausa) or self.pausa < 0:
            raise ValueError("pausa debe ser finita y no negativa.")

        if type(self.reintentos) is not int or self.reintentos < 0:
            raise ValueError("reintentos debe ser un entero no negativo.")


@dataclass(frozen=True, kw_only=True)
class Observacion:
    """
    Valor publicado o calculado dentro de una única fuente.

    Parameters
    ----------
    territorio, variable, periodo, identificador, unidad, fuente : str
        Identidad territorial, conceptual, temporal y procedencia del valor.
    valor : float or None
        Medición numérica, o ausencia explícita de información.
    año : int or None
        Año de referencia, sin sustituir el período original.
    url : str
        Recurso público del que procede la observación.
    codigo : str or None, optional
        CUT explícito, si la publicación lo incluye.
    nivel : str, default='comuna'
        Nivel territorial declarado por la fuente.
    estado : str, default='observado'
        Calidad o estado de la observación según la fuente.
    descripcion, categoria, sentido, tema : str, optional
        Metadatos, sin completar decisiones no establecidas.
    nombre_base, descripcion_base : str or None, optional
        Textos leídos directamente de la fuente, sin completar con títulos
        ni explicaciones redactados por el recolector.
    subsistema : str or None, optional
        Asignación opcional. Los recolectores la obtienen del registro manual
        al guardar sus CSV, junto a las demás decisiones ICC.
    url_institucion : str, optional
        Sitio de la institución o publicación original.
    limite_inferior, limite_superior : float, optional
        Extremos del intervalo publicado para la observación. Se conservan
        como metadatos y no definen límites de normalización del ICC.
    notas : str, optional
        Advertencias o antecedentes particulares del registro publicado.
    """

    territorio: str
    variable: str
    valor: float | None
    año: int | None
    periodo: str
    identificador: str
    unidad: str
    fuente: str
    url: str
    subsistema: str | None = None
    codigo: str | None = None
    nivel: str = "comuna"
    estado: str = "observado"
    descripcion: str | None = None
    nombre_base: str | None = None
    descripcion_base: str | None = None
    categoria: str | None = None
    sentido: str | None = None
    tema: str | None = None
    url_institucion: str | None = None
    limite_inferior: float | None = None
    limite_superior: float | None = None
    notas: str | None = None


def normalizar_texto(texto: str) -> str:
    """
    Homogeneizar rótulos para reconocer encabezados y nombres publicados.

    Parameters
    ----------
    texto : str
        Rótulo original.

    Returns
    -------
    str
        Texto sin diacríticos, en minúsculas y con espacios normalizados.
    """
    descompuesto = unicodedata.normalize("NFKD", texto)

    return " ".join(
        "".join(
            caracter for caracter in descompuesto if not unicodedata.combining(caracter)
        )
        .lower()
        .split()
    )


def numero_publicado(valor: object) -> float | None:
    """
    Interpretar números y marcas explícitas de reserva o ausencia.

    Parameters
    ----------
    valor : object
        Celda numérica o texto con coma decimal y puntos de miles.

    Returns
    -------
    float or None
        Valor finito, o None si la fuente reserva u omite la cifra.
    """
    if valor is None:
        return None

    if isinstance(valor, bool):
        raise TypeError("Un valor booleano no es una medición.")

    if isinstance(valor, str):
        texto = valor.strip()
        if texto.lower() in ("", "*", "**", "-", "s/i", "s/d", "nan", "na", "n/a"):
            return None

        valor = texto.replace(".", "").replace(",", ".") if "," in texto else texto

    resultado = float(cast(float | str, valor))
    if not math.isfinite(resultado):
        raise ValueError(f"La fuente contiene un número no finito: {valor}")

    return resultado


def _fila(observacion: Observacion) -> dict[str, str | int | float]:
    """Validar una observación y convertirla al esquema CSV común, con NaN explícitos."""
    if not observacion.territorio.strip() or not observacion.identificador.strip():
        raise ValueError("Falta la identidad territorial o del indicador.")

    if (
        observacion.codigo is not None
        and re.fullmatch(r"\d{5}", observacion.codigo) is None
    ):
        raise ValueError(f"CUT inválido: {observacion.codigo}")

    if observacion.valor is not None and not math.isfinite(observacion.valor):
        raise ValueError("El valor debe ser finito o None.")

    valores = (
        observacion.territorio,
        observacion.variable,
        observacion.subsistema,
        observacion.valor,
        observacion.sentido,
        observacion.categoria,
        observacion.descripcion,
        texto_base(observacion.nombre_base),
        texto_base(observacion.descripcion_base),
        observacion.año,
        observacion.periodo,
        observacion.identificador,
        "%"
        if observacion.unidad.strip().lower() == "porcentaje"
        else observacion.unidad,
        observacion.fuente,
        observacion.estado,
        observacion.codigo,
        observacion.nivel,
        observacion.url,
        observacion.tema,
        observacion.url_institucion,
        observacion.limite_inferior,
        observacion.limite_superior,
        observacion.notas,
    )

    fila = {
        columna: "NaN" if valor is None else valor
        for columna, valor in zip(COLUMNAS_DATOS, valores, strict=True)
    }
    fila.update(dict.fromkeys(CAMPOS_ANOTACIONES, "NaN"))

    return fila


def _escribir_observaciones(
    escritor: csv.DictWriter[str],
    observaciones: Iterable[Observacion],
    clasificaciones: Clasificaciones,
    conjunto: str | None,
) -> None:
    """Escribir la tabla temporal con clasificación y rechazar observaciones duplicadas."""
    escritor.writeheader()
    claves: set[tuple[str, str, str]] = set()
    for observacion in observaciones:
        clave = (
            observacion.identificador,
            observacion.codigo or observacion.territorio,
            observacion.periodo,
        )
        if clave in claves:
            raise ValueError(f"Observación duplicada: {clave}")

        claves.add(clave)
        fila = _fila(observacion)
        if conjunto is not None:
            fila.update(
                anotaciones_csv(clasificaciones, conjunto, observacion.identificador)
            )

        escritor.writerow(fila)

    if not claves:
        raise FuenteAusente("La fuente carece de observaciones para el año solicitado.")


def guardar_observaciones(
    observaciones: Iterable[Observacion],
    configuracion: ConfiguracionFuente,
    nombre: str = "indicadores",
    metadatos: Mapping[str, object] | None = None,
    *,
    conjunto: str | None = None,
) -> Path:
    """
    Guardar la tabla temporal de una fuente con sus definiciones publicadas.

    Parameters
    ----------
    observaciones : iterable of Observacion
        Datos de una única fuente, sin claves territoriales o temporales repetidas.
    configuracion : ConfiguracionFuente
        Carpeta de salida de la fuente.
    nombre : str, default='indicadores'
        Nombre base del CSV y de su archivo de metadatos.
    metadatos : mapping, optional
        Definiciones, limitaciones y reglas de elaboración de la fuente.
    conjunto : str, optional
        Fuente y, cuando corresponde, tabla de origen para buscar la clasificación.
        Las decisiones manuales se unen a los datos mediante el ID del indicador.

    Returns
    -------
    pathlib.Path
        CSV escrito después de validar todas las observaciones.
    """
    directorio = configuracion.directorio_salida
    clasificaciones = cargar_clasificaciones(configuracion.archivo_clasificacion)

    directorio.mkdir(parents=True, exist_ok=True)
    destino = directorio / f"{nombre}.csv"

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=directorio,
        delete=False,
    ) as archivo:
        temporal = Path(archivo.name)

        try:
            escritor: csv.DictWriter[str] = csv.DictWriter(archivo, fieldnames=COLUMNAS)
            _escribir_observaciones(escritor, observaciones, clasificaciones, conjunto)
        except BaseException:
            archivo.close()
            temporal.unlink(missing_ok=True)
            raise

    try:
        guardar_json(
            directorio / f"{nombre}.metadatos.json",
            dict(metadatos or {}),
        )
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)

    return destino


def conjunto_de_datos(archivo: Path) -> str:
    """
    Identificar la fuente y distinguir las tablas publicadas por SII y RETC.

    Parameters
    ----------
    archivo : pathlib.Path
        CSV guardado en la carpeta de su fuente.

    Returns
    -------
    str
        Fuente o clave fuente/tabla, utilizada para identificar indicadores.
    """
    fuente = archivo.parent.name
    if fuente in ("casen", "casen_2024"):
        return "observatorio_publico"

    return f"{fuente}/{archivo.stem}" if fuente in ("sii", "retc") else fuente
