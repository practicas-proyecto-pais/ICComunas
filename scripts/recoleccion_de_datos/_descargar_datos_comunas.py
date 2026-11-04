"""Descargar indicadores comunales de https://observatoriopublico.cl/datos/api/."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

type ValorJSON = (
    None | bool | int | float | str | list[ValorJSON] | dict[str, ValorJSON]
)
type ObjetoJSON = dict[str, ValorJSON]

logger = logging.getLogger(__name__)

CAMPOS_VALOR = frozenset(
    [
        "nivel",
        "codigo",
        "territorio",
        "periodo",
        "valor",
        "numerador",
        "denominador",
        "estado",
        "nota",
        "dudoso",
        "limite_inferior",
        "limite_superior",
        "territorio_distinto",
    ]
)

CAMPOS_INDICADOR = frozenset(
    [
        "id",
        "nombre",
        "tema",
        "pregunta",
        "alcance",
        "descripcion",
        "calculo",
        "unidad",
        "decimales",
        "es_conteo",
        "tipo_dato",
        "periodo_publicado",
        "periodos",
        "fuente",
        "version_fuente",
        "licencia",
        "advertencias",
        "rupturas",
        "proxima_actualizacion",
        "metodologia",
        "pagina",
        "datos",
    ]
)

CAMPOS_FUENTE = frozenset(
    ["id", "nombre", "institucion", "url", "condiciones", "cita", "licencia"]
)

CAMPOS_LICENCIA = frozenset(
    ["id", "nombre", "spdx", "url", "uso_comercial", "condicion"]
)

CAMPOS_COMUNA = frozenset(
    [
        "cut",
        "nombre",
        "slug",
        "cut_provincia",
        "cut_region",
        "tiene_municipio",
        "administrada_por",
        "pagina",
        "datos",
        "provincia",
        "region",
        "codigo_postal",
    ]
)


@dataclass(frozen=True, kw_only=True)
class ConfiguracionDescarga:
    """
    Parámetros de consulta, selección temporal y escritura.

    Parameters
    ----------
    archivo_salida : pathlib.Path
        JSON de destino, sustituido únicamente al finalizar correctamente.
    años : tuple of int, optional
        Años seleccionados. None conserva todos los períodos disponibles.
    codigos_comunas : tuple of str, optional
        Códigos CUT de cinco dígitos. None selecciona todas las comunas.
    espera_media : float
        Media del tiempo entre consultas, en segundos.
    espera_varianza : float
        Varianza del tiempo entre consultas, en segundos cuadrados.
    tiempo_limite : float
        Tiempo máximo de espera de una operación de red, en segundos.
    max_reintentos : int
        Reintentos por errores de red, HTTP 408, 429 o 5xx.
    espera_reintento : float
        Base del retroceso exponencial. También se respeta Retry-After.
    semilla : int, optional
        Semilla para reproducir las esperas lognormales.
    directorio_cache : pathlib.Path, optional
        Caché de indicadores por versión publicada. None la desactiva.
    año_periodos_compuestos : {'inicio', 'fin'}
        Extremo que determina el año de temporadas y horizontes. No se reparten
        ni se duplican valores entre años. Se conserva el período original.
    url_api : str
        Dirección base de la API v1.
    """

    archivo_salida: Path
    años: tuple[int, ...] | None = None
    codigos_comunas: tuple[str, ...] | None = None
    espera_media: float = 2.0
    espera_varianza: float = 1.0
    tiempo_limite: float = 60.0
    max_reintentos: int = 4
    espera_reintento: float = 5.0
    semilla: int | None = None
    directorio_cache: Path | None = None
    año_periodos_compuestos: Literal["inicio", "fin"] = "inicio"
    url_api: str = "https://observatoriopublico.cl/api/v1/"

    def __post_init__(self) -> None:
        """Comprobar los rangos y la coherencia de los parámetros de descarga."""
        for nombre in ("espera_media", "espera_varianza", "espera_reintento"):
            valor = getattr(self, nombre)
            if not math.isfinite(valor) or valor < 0:
                raise ValueError(f"{nombre} debe ser finito y no negativo.")

        if self.espera_media == 0 and self.espera_varianza != 0:
            raise ValueError("Una espera de media cero requiere varianza cero.")

        if not math.isfinite(self.tiempo_limite) or self.tiempo_limite <= 0:
            raise ValueError("tiempo_limite debe ser finito y positivo.")

        if type(self.max_reintentos) is not int or self.max_reintentos < 0:
            raise ValueError("max_reintentos debe ser un entero no negativo.")

        if self.años is not None and (
            not self.años
            or any(type(año) is not int or not 1 <= año <= 9999 for año in self.años)
        ):
            raise ValueError("años debe contener enteros entre 1 y 9999, o ser None.")

        if self.codigos_comunas is not None and (
            not self.codigos_comunas
            or any(
                re.fullmatch(r"[0-9]{5}", codigo) is None
                for codigo in self.codigos_comunas
            )
        ):
            raise ValueError("Los códigos CUT deben ser textos de cinco dígitos.")

        if self.año_periodos_compuestos not in ("inicio", "fin"):
            raise ValueError("año_periodos_compuestos debe ser inicio o fin.")


def _objeto(valor: ValorJSON, contexto: str) -> ObjetoJSON:
    """Exigir un objeto JSON e identificar el recurso si su estructura es inválida."""
    if not isinstance(valor, dict):
        raise TypeError(f"Se esperaba un objeto JSON en {contexto}.")
    return valor


def _objetos(valor: ValorJSON, contexto: str) -> list[ObjetoJSON]:
    """Validar una lista JSON y comprobar que todos sus elementos sean objetos."""
    if not isinstance(valor, list):
        raise TypeError(f"Se esperaba una lista JSON en {contexto}.")
    return [_objeto(elemento, contexto) for elemento in valor]


def _texto(valor: ValorJSON, contexto: str) -> str:
    """Exigir un texto no vacío para los identificadores y campos obligatorios."""
    if not isinstance(valor, str) or not valor:
        raise ValueError(f"Falta un texto válido en {contexto}.")
    return valor


def _completar(datos: ObjetoJSON, campos: frozenset[str]) -> ObjetoJSON:
    """Completar con null los campos ausentes y conservar los atributos adicionales."""
    return {campo: datos.get(campo) for campo in sorted(campos | datos.keys())}


def _guardar_json(destino: Path, datos: ValorJSON) -> None:
    """Sustituir el destino solo después de escribir un JSON válido por completo."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destino.parent, delete=False, suffix=".tmp"
    ) as archivo:
        temporal = Path(archivo.name)
        try:
            json.dump(datos, archivo, ensure_ascii=False, allow_nan=False)
        except BaseException:
            archivo.close()
            temporal.unlink(missing_ok=True)
            raise
    try:
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)


def _segundos_retry_after(cabecera: str | None) -> float:
    """Interpretar Retry-After como segundos o fecha HTTP, usando cero si es inválido."""
    if cabecera is None:
        return 0.0
    try:
        segundos = float(cabecera)
    except ValueError:
        try:
            fecha = parsedate_to_datetime(cabecera)
            segundos = (fecha - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return 0.0
    return max(0.0, segundos) if math.isfinite(segundos) else 0.0


class ObservatorioAPI:
    """Cliente secuencial con pausas configurables, caché y reintentos de consulta."""

    def __init__(self, configuracion: ConfiguracionDescarga) -> None:
        """Inicializar el cliente y el generador de esperas con la configuración."""
        self.configuracion = configuracion
        self.aleatorio = random.Random(configuracion.semilla)
        self.consultas = 0

    def _espera(self) -> float:
        """Sortear una pausa no negativa con la media y varianza configuradas."""
        media = self.configuracion.espera_media
        varianza = self.configuracion.espera_varianza

        if media == 0 or varianza == 0:
            return media

        sigma_cuadrado = math.log1p(varianza / media**2)

        return self.aleatorio.lognormvariate(
            math.log(media) - sigma_cuadrado / 2, math.sqrt(sigma_cuadrado)
        )

    def leer(self, recurso: str, generado: str | None = None) -> ObjetoJSON:
        """
        Obtener un recurso JSON y comprobar su versión de publicación.

        Parameters
        ----------
        recurso : str
            Ruta relativa a la API, como indicadores/poblacion.json.
        generado : str, optional
            Fecha de publicación esperada. Permite reutilizar la caché de esa
            versión cuando hay un directorio de caché configurado.

        Returns
        -------
        dict
            Respuesta de la API o contenido de una entrada válida de caché.

        Raises
        ------
        ValueError
            Si el recurso consultado pertenece a otra publicación.

        Notes
        -----
        Sin una publicación esperada, el recurso se consulta siempre en la red.
        Las entradas de caché ilegibles se vuelven a descargar.
        """
        cache: Path | None = None
        if self.configuracion.directorio_cache is not None and generado is not None:
            identidad = f"{self.configuracion.url_api}|{generado}|{recurso}"
            nombre = hashlib.sha256(identidad.encode()).hexdigest() + ".json"
            cache = self.configuracion.directorio_cache / nombre
            if cache.is_file():
                try:
                    datos = _objeto(
                        json.loads(cache.read_text(encoding="utf-8")), recurso
                    )
                    if datos.get("generado") == generado:
                        return datos
                except (ValueError, TypeError, UnicodeError):
                    logger.warning(
                        "Se volverá a descargar la caché inválida: %s", cache
                    )

        datos = self._consultar(recurso)
        if generado is not None and datos.get("generado") != generado:
            raise ValueError(
                "La publicación cambió durante la descarga; vuelva a ejecutar."
            )

        if cache is not None:
            _guardar_json(cache, datos)

        return datos

    def _consultar(self, recurso: str) -> ObjetoJSON:
        """
        Consultar la API con pausas y reintentar los errores transitorios.

        Cada reintento respeta el mayor tiempo entre la pausa aleatoria, el
        retroceso exponencial y Retry-After. Los demás errores se propagan.
        """
        configuracion = self.configuracion
        url = configuracion.url_api.rstrip("/") + "/" + recurso
        solicitud = Request(url, headers={"User-Agent": "ICC-datos-comunales/1.0"})

        espera_minima = 0.0

        for intento in range(configuracion.max_reintentos + 1):
            if self.consultas:
                time.sleep(max(self._espera(), espera_minima))

            self.consultas += 1

            try:
                with urlopen(
                    solicitud, timeout=configuracion.tiempo_limite
                ) as respuesta:
                    return _objeto(json.load(respuesta), recurso)

            except (URLError, TimeoutError, ConnectionError) as error:
                espera_minima = configuracion.espera_reintento * 2**intento
                if isinstance(error, HTTPError):
                    espera_minima = max(
                        espera_minima,
                        _segundos_retry_after(error.headers.get("Retry-After")),
                    )

                    reintentable = error.code in (408, 429) or 500 <= error.code <= 599
                    error.close()
                    if not reintentable:
                        raise

                if intento == configuracion.max_reintentos:
                    raise

                logger.warning("Reintento %s para %s: %s", intento + 1, recurso, error)

        raise RuntimeError("No se pudo consultar la API.")


@dataclass(frozen=True)
class _Indicador:
    metadatos: ObjetoJSON
    fuente: ValorJSON
    generado: str


@dataclass(frozen=True)
class _Observacion:
    indicador: _Indicador
    valor: ObjetoJSON


type SeriesComunales = dict[str, dict[str, list[_Observacion]]]


def _año_periodo(periodo: ValorJSON, extremo: Literal["inicio", "fin"]) -> str:
    """Asignar años, meses e intervalos a un año o a SIN_PERIODO si falta la fecha."""
    if periodo is None:
        return "SIN_PERIODO"

    texto = _texto(periodo, "periodo")
    if re.fullmatch(r"[0-9]{4}", texto):
        return texto

    if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", texto):
        return texto[:4]

    if re.fullmatch(r"[0-9]{4}-[0-9]{4}", texto) and texto[:4] <= texto[5:]:
        return texto[:4] if extremo == "inicio" else texto[5:]

    raise ValueError(f"Período no reconocido: {texto!r}.")


def _seleccionar_comunas(
    territorios: ObjetoJSON, configuracion: ConfiguracionDescarga
) -> dict[str, ObjetoJSON]:
    """Seleccionar comunas por CUT y resolver sus metadatos territoriales explícitos."""
    provincias = {
        _texto(fila.get("cut"), "CUT provincial"): fila.get("nombre")
        for fila in _objetos(territorios.get("provincias"), "provincias")
    }
    regiones = {
        _texto(fila.get("cut"), "CUT regional"): fila.get("nombre")
        for fila in _objetos(territorios.get("regiones"), "regiones")
    }

    seleccion: dict[str, ObjetoJSON] = {}
    nombres: set[str] = set()
    filas = _objetos(territorios.get("comunas"), "comunas")
    campos = CAMPOS_COMUNA | frozenset(campo for fila in filas for campo in fila)

    for fila in filas:
        codigo = _texto(fila.get("cut"), "CUT comunal")
        if re.fullmatch(r"[0-9]{5}", codigo) is None:
            raise ValueError(f"CUT comunal inválido: {codigo!r}.")

        if (
            configuracion.codigos_comunas is not None
            and codigo not in configuracion.codigos_comunas
        ):
            continue

        nombre = _texto(fila.get("nombre"), "nombre de comuna")

        if codigo in seleccion or nombre in nombres:
            raise ValueError(f"Comuna duplicada en el catálogo: {nombre} ({codigo}).")

        nombres.add(nombre)

        metadatos = _completar(fila, campos)
        metadatos["provincia"] = provincias.get(str(fila.get("cut_provincia")))
        metadatos["region"] = regiones.get(str(fila.get("cut_region")))
        metadatos["fuente_territorial"] = territorios.get("fuente")

        seleccion[codigo] = metadatos

    if configuracion.codigos_comunas is not None:
        desconocidos = set(configuracion.codigos_comunas) - seleccion.keys()
        if desconocidos:
            raise ValueError(f"Códigos CUT desconocidos: {sorted(desconocidos)}.")

    if not seleccion:
        raise ValueError("El catálogo no contiene comunas seleccionables.")

    return seleccion


def _fuente_completa(valor: ValorJSON) -> ValorJSON:
    """Completar los atributos de la fuente y su licencia sin inferir información."""
    if valor is None:
        return None
    fuente = _completar(_objeto(valor, "fuente"), CAMPOS_FUENTE)
    licencia = fuente.get("licencia")
    if isinstance(licencia, dict):
        fuente["licencia"] = _completar(licencia, CAMPOS_LICENCIA)
    return fuente


def _agregar_observaciones(
    datos: ObjetoJSON,
    indicador: _Indicador,
    series: SeriesComunales,
    configuracion: ConfiguracionDescarga,
    campos_valor: set[str],
) -> int:
    """
    Añadir las observaciones comunales seleccionadas y devolver su cantidad.

    Se filtran las comunas y los años configurados, conservando también los
    registros sin período y los campos adicionales publicados por la API.
    """
    cantidad = 0
    años = None if configuracion.años is None else set(map(str, configuracion.años))

    for valor in _objetos(datos.get("valores"), "valores del indicador"):
        if valor.get("nivel") != "comuna":
            continue

        codigo = _texto(valor.get("codigo"), "código de la observación comunal")

        if codigo not in series:
            if configuracion.codigos_comunas is None:
                raise ValueError(f"Observación para una comuna desconocida: {codigo}.")
            continue

        año = _año_periodo(valor.get("periodo"), configuracion.año_periodos_compuestos)

        if años is not None and año != "SIN_PERIODO" and año not in años:
            continue

        campos_valor.update(valor)
        series[codigo].setdefault(año, []).append(_Observacion(indicador, valor))
        cantidad += 1

    return cantidad


def _registro(
    observacion: _Observacion,
    campos_indicador: frozenset[str],
    campos_valor: frozenset[str],
) -> ObjetoJSON:
    """Reunir el valor, la fuente y los metadatos del indicador para el JSON final."""
    metadatos = _completar(observacion.indicador.metadatos, campos_indicador)
    licencia = metadatos.get("licencia")

    if isinstance(licencia, dict):
        metadatos["licencia"] = _completar(licencia, CAMPOS_LICENCIA)

    registro = {
        campo.upper(): valor
        for campo, valor in _completar(observacion.valor, campos_valor).items()
    }

    registro.update(
        ID_INDICADOR=metadatos.get("id"),
        INDICADOR=metadatos.get("nombre"),
        TEMA=metadatos.get("tema"),
        UNIDAD=metadatos.get("unidad"),
        FUENTE=observacion.indicador.fuente,
        LICENCIA=metadatos.get("licencia"),
        METADATOS_INDICADOR=metadatos,
        GENERADO=observacion.indicador.generado,
    )
    return registro


def _escribir_resultado(
    destino: Path,
    comunas: dict[str, ObjetoJSON],
    series: SeriesComunales,
    campos_indicador: frozenset[str],
    campos_valor: frozenset[str],
) -> None:
    """Guardar las listas por comuna y año sin sustituir el destino ante un error."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destino.parent, delete=False, suffix=".tmp"
    ) as archivo:
        temporal = Path(archivo.name)

        try:
            archivo.write("{\n")
            for posicion, (codigo, metadatos) in enumerate(comunas.items()):
                if posicion:
                    archivo.write(",\n")
                nombre = _texto(metadatos.get("nombre"), "nombre de comuna")
                archivo.write(json.dumps(nombre, ensure_ascii=False) + ": ")
                comuna: ObjetoJSON = {"METADATOS_CONSTANTES": metadatos}

                for año, observaciones in sorted(series[codigo].items()):
                    registros: list[ValorJSON] = [
                        _registro(observacion, campos_indicador, campos_valor)
                        for observacion in observaciones
                    ]
                    comuna[año] = registros
                json.dump(
                    comuna, archivo, ensure_ascii=False, allow_nan=False, indent=2
                )

            archivo.write("\n}\n")

        except BaseException:
            archivo.close()
            temporal.unlink(missing_ok=True)
            raise

    try:
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)


def _leer_catalogos(
    cliente: ObservatorioAPI,
) -> tuple[ObjetoJSON, ObjetoJSON, ObjetoJSON]:
    """Leer territorios, indicadores y fuentes de una misma publicación."""
    territorios = cliente.leer("territorios.json")
    generado = _texto(territorios.get("generado"), "fecha de publicación")
    catalogo = cliente.leer("indicadores.json")
    fuentes = cliente.leer("fuentes.json")

    for recurso in (catalogo, fuentes):
        if recurso.get("generado") != generado:
            raise ValueError("Los catálogos pertenecen a publicaciones distintas.")

    return territorios, catalogo, fuentes


def _recopilar_indicadores(
    cliente: ObservatorioAPI,
    catalogo: ObjetoJSON,
    fuentes: ObjetoJSON,
    series: SeriesComunales,
) -> tuple[frozenset[str], frozenset[str]]:
    """
    Descargar indicadores comunales y reunir sus observaciones y campos.

    Se comprueba la identidad de cada indicador y se preservan los atributos
    publicados para completar con null las ausencias al escribir el resultado.
    """
    generado = _texto(catalogo.get("generado"), "fecha de publicación")
    fuentes_por_id = {
        _texto(fuente.get("id"), "id de fuente"): fuente
        for fuente in _objetos(fuentes.get("fuentes"), "fuentes")
    }

    indicadores = [
        indicador
        for indicador in _objetos(catalogo.get("indicadores"), "indicadores")
        if indicador.get("alcance") not in ("region", "pais")
    ]

    if not indicadores:
        raise ValueError("El catálogo no contiene indicadores comunales.")

    campos_indicador = set(CAMPOS_INDICADOR)
    campos_valor = set(CAMPOS_VALOR)
    identificadores: set[str] = set()

    for posicion, entrada in enumerate(indicadores, start=1):
        identificador = _texto(entrada.get("id"), "id de indicador")
        if identificador in identificadores:
            raise ValueError(f"Indicador duplicado: {identificador}.")

        identificadores.add(identificador)
        recurso = f"indicadores/{quote(identificador, safe='')}.json"
        datos = cliente.leer(recurso, generado)

        metadatos = entrada | _objeto(datos.get("indicador"), recurso)
        if metadatos.get("id") != identificador:
            raise ValueError(f"Identificador inconsistente en {recurso}.")

        fuente = datos.get("fuente")
        if fuente is None:
            fuente = fuentes_por_id.get(str(metadatos.get("fuente")))

        indicador = _Indicador(metadatos, _fuente_completa(fuente), generado)
        campos_indicador.update(metadatos)
        cantidad = _agregar_observaciones(
            datos, indicador, series, cliente.configuracion, campos_valor
        )

        logger.info(
            "Indicador %s/%s: %s (%s registros)",
            posicion,
            len(indicadores),
            identificador,
            cantidad,
        )

    return frozenset(campos_indicador), frozenset(campos_valor)


def descargar_datos_comunas(configuracion: ConfiguracionDescarga) -> Path:
    """
    Recopilar todos los indicadores comunales y guardar un único JSON.

    Parameters
    ----------
    configuracion : ConfiguracionDescarga
        Destino, años, comunas, caché y parámetros de consulta.

    Returns
    -------
    pathlib.Path
        Ruta del JSON con metadatos constantes y listas de registros por año.

    Notes
    -----
    Se consultan los catálogos vigentes y los archivos completos por indicador,
    conservando únicamente observaciones de nivel comuna. Las ausencias se
    escriben como null, sin imputar valores. Los registros sin período se
    conservan en SIN_PERIODO incluso al filtrar años. Los años solicitados sin
    observaciones contienen una lista vacía. La caché permite retomar una descarga
    de la misma publicación. Un error impide sustituir el destino existente.
    """
    cliente = ObservatorioAPI(configuracion)
    territorios, catalogo, fuentes = _leer_catalogos(cliente)
    comunas = _seleccionar_comunas(territorios, configuracion)

    series: SeriesComunales = {
        codigo: {str(año): [] for año in configuracion.años or ()} for codigo in comunas
    }

    campos_indicador, campos_valor = _recopilar_indicadores(
        cliente, catalogo, fuentes, series
    )

    _escribir_resultado(
        configuracion.archivo_salida, comunas, series, campos_indicador, campos_valor
    )

    logger.info(
        "JSON guardado: %s (%s comunas)", configuracion.archivo_salida, len(comunas)
    )

    return configuracion.archivo_salida
