"""Asignaciones ICC revisadas, identificadas por fuente e indicador."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import cast

from .periodos import ExcepcionesTemporales, validar_excepciones

ARCHIVO_CLASIFICACION = (
    Path(__file__).resolve().parents[1] / "datos_icc/clasificacion_variables.json"
)
CAMPOS_CLASIFICACION = ("Subsistema", "Categoría", "Sentido")
CAMPOS_BASE = ("Nombre base", "Descripción base")
CAMPOS_DESCRIPTIVOS = ("Nombre", "Descripción")
CAMPOS_INTERNOS = ("Grupo de revisión", "Comentarios de clasificación")
CAMPOS_ANOTACIONES = (
    *CAMPOS_INTERNOS,
    "Nombre ICC",
    "En estudio 2016",
)
CAMPOS_MANUALES = (*CAMPOS_DESCRIPTIVOS, *CAMPOS_CLASIFICACION, *CAMPOS_ANOTACIONES)
CAMPOS_COMUNALES = (
    "Nombre",
    "Descripción",
    "Subsistema",
    *CAMPOS_INTERNOS,
    "En estudio 2016",
)
CATEGORIAS_POR_SUBSISTEMA = {
    "Economía": {"Mercado de Trabajo", "Productividad", "Dinámica Empresarial"},
    "Gobernanza": {"Proyecto de Desarrollo", "Eficiencia Pública", "Transparencia"},
    "Innovación": {
        "Ecosistema de Innovación",
        "Capacidad de Innovación",
        "Capital Humano Avanzado",
    },
    "Sociedad": {"Confianza", "Movilidad Social", "Apertura a Redes Externas"},
    "Urbanismo": {"Calidad de Vida", "Bienes Públicos", "Entorno Urbano"},
    "Sostenibilidad ambiental": {
        "Recursos Naturales y Ecosistemas",
        "Emisiones y Calidad Ambiental",
        "Transición Energética",
    },
    "Resiliencia territorial": {
        "Exposición a Riesgos",
        "Infraestructura y Continuidad de Servicios",
        "Capacidad de Respuesta",
    },
    "Neutro": set(),
}

type FichaClasificacion = dict[str, str | bool | None]
type Clasificaciones = dict[str, FichaClasificacion]


def clave_variable(conjunto: str, identificador: str) -> str:
    """
    Identificar una variable sin ligar Censo y CASEN al año de descarga.

    Parameters
    ----------
    conjunto : str
        Fuente o conjunto de datos. Se retira el año inicial de Censo y CASEN.
    identificador : str
        Identificador publicado del indicador.

    Returns
    -------
    str
        Clave fuente:identificador, sin espacios en los extremos.

    Raises
    ------
    ValueError
        Si falta la fuente o el identificador.
    """
    conjunto = re.sub(r"^(censo|casen)_\d{4}(?=/|$)", r"\1", conjunto.strip())
    if not conjunto or not identificador.strip():
        raise ValueError("Falta el conjunto de datos o el ID Indicador.")

    return f"{conjunto}:{identificador.strip()}"


def validar_ficha(
    ficha: object, clave: str, *, comunal: bool = False, exigir_metadatos: bool = True
) -> FichaClasificacion:
    """
    Validar los metadatos antes de reemplazar un JSON o un CSV.

    Parameters
    ----------
    ficha : object
        Diccionario con las decisiones manuales, que pueden ser nulas.
    clave : str
        Identidad fuente:identificador utilizada en los mensajes de error.
    comunal : bool, default=False
        Validar los campos propios de un atributo comunal.
    exigir_metadatos : bool, default=True
        Exigir Nombre y Descripción no vacíos. False permite preparar la unión
        con los datos extraídos antes de validar el registro completo.

    Returns
    -------
    dict of str to str or bool or None
        Ficha validada con los campos manuales admitidos.

    Raises
    ------
    ValueError
        Si faltan campos conceptuales, hay campos ajenos al registro o sus
        valores tienen un tipo o sentido inválido.
    """
    admitidos = CAMPOS_COMUNALES if comunal else CAMPOS_MANUALES
    obligatorios = {"Subsistema", "En estudio 2016"}
    if not comunal:
        obligatorios.update(CAMPOS_CLASIFICACION)

    if exigir_metadatos:
        obligatorios.update(CAMPOS_DESCRIPTIVOS)
    if not isinstance(ficha, dict) or not set(obligatorios).issubset(ficha):
        raise ValueError(f"Clasificación incompleta para {clave}.")

    adicionales = ficha.keys() - set(admitidos)
    if adicionales:
        raise ValueError(
            f"Campos ajenos a las decisiones manuales en {clave}: {sorted(adicionales)}"
        )

    for campo, valor in ficha.items():
        esperado = bool if campo == "En estudio 2016" else str
        if valor is not None and not isinstance(valor, esperado):
            raise ValueError(f"Tipo inválido para {campo} en {clave}.")

    for campo in CAMPOS_DESCRIPTIVOS:
        valor = ficha.get(campo)
        if exigir_metadatos and (not isinstance(valor, str) or not valor.strip()):
            raise ValueError(f"Falta {campo} para {clave}.")

    if ficha["En estudio 2016"] is None:
        raise ValueError(f"Falta En estudio 2016 en {clave}.")

    subsistema, categoria = ficha["Subsistema"], ficha.get("Categoría")
    if subsistema is not None and subsistema not in CATEGORIAS_POR_SUBSISTEMA:
        raise ValueError(f"Subsistema desconocido en {clave}: {subsistema}.")

    if categoria is not None and (
        subsistema is None
        or categoria not in CATEGORIAS_POR_SUBSISTEMA.get(subsistema, set())
    ):
        raise ValueError(f"Categoría incompatible con el subsistema en {clave}.")

    if not comunal and ficha["Sentido"] not in ("positivo", "negativo", "neutro"):
        raise ValueError(f"Sentido inválido para {clave}: {ficha['Sentido']}")

    return dict(ficha)


def cargar_registro(
    archivo: Path, *, exigir_metadatos: bool = True
) -> dict[str, object]:
    """
    Leer y validar las decisiones vigentes junto con sus antecedentes de 2016.

    Parameters
    ----------
    archivo : pathlib.Path
        JSON de clasificación de versión 1.
    exigir_metadatos : bool, default=True
        Validar Nombre y Descripción. False se reserva para cargar las decisiones
        antes de completar esos campos mediante los recolectores.

    Returns
    -------
    dict of str to object
        Registro con las variables validadas y el historial, cuando existe.

    Raises
    ------
    ValueError
        Si la versión, las claves, las fichas o las referencias son inválidas.
    TypeError
        Si las variables o el historial tienen una estructura incompatible.
    """
    contenido = json.loads(archivo.read_text(encoding="utf-8-sig"))
    if not isinstance(contenido, dict) or contenido.get("version") != 1:
        raise ValueError("El JSON de clasificación debe tener version 1.")

    if contenido.keys() - {
        "version",
        "variables",
        "datos_comunales",
        "desactualizadas",
        "excepciones_temporales",
    }:
        raise ValueError(
            "El registro solo admite version, variables, datos_comunales, desactualizadas y excepciones_temporales."
        )

    for apartado in ("variables", "datos_comunales"):
        fichas = contenido.get(apartado, {} if apartado == "datos_comunales" else None)
        if not isinstance(fichas, dict):
            raise TypeError(f"El registro debe contener un objeto {apartado}.")

        validadas = {}
        for clave, ficha in fichas.items():
            if not isinstance(clave, str) or ":" not in clave:
                raise ValueError("Cada clave debe contener fuente:identificador.")

            conjunto, identificador = clave.split(":", 1)
            if clave_variable(conjunto, identificador) != clave:
                raise ValueError(f"La clave no es independiente del año: {clave}")

            validadas[clave] = validar_ficha(
                ficha,
                clave,
                comunal=apartado == "datos_comunales",
                exigir_metadatos=exigir_metadatos,
            )

        contenido[apartado] = validadas

    variables = contenido["variables"]
    comunales = contenido["datos_comunales"]
    if repetidas := variables.keys() & comunales.keys():
        raise ValueError(f"Claves presentes en ambos apartados: {sorted(repetidas)}")

    nombres = [
        ficha.get("Nombre")
        for ficha in comunales.values()
        if ficha.get("Nombre") is not None
    ]
    if len(nombres) != len(set(nombres)):
        raise ValueError("Los nombres de los datos comunales deben ser únicos.")

    if "desactualizadas" in contenido:
        _validar_desactualizadas(
            contenido["desactualizadas"], {**variables, **comunales}
        )

    if "excepciones_temporales" in contenido:
        contenido["excepciones_temporales"] = validar_excepciones(
            contenido["excepciones_temporales"], variables.keys() | comunales.keys()
        )

    return contenido


def cargar_excepciones_temporales(archivo: Path | None) -> ExcepcionesTemporales:
    """
    Leer las excepciones de período del registro compartido.

    Parameters
    ----------
    archivo : pathlib.Path or None
        Registro validado de la extracción. None desactiva las excepciones.

    Returns
    -------
    dict
        Excepciones por indicador. Un registro sin el apartado devuelve {}.
    """
    if archivo is None:
        return {}

    registro = cargar_registro(archivo, exigir_metadatos=False)
    return cast(ExcepcionesTemporales, registro.get("excepciones_temporales", {}))


def _validar_desactualizadas(historial: object, variables: Clasificaciones) -> None:
    """Validar motivos históricos y referencias a reemplazos del registro vigente."""
    if not isinstance(historial, dict):
        raise TypeError("desactualizadas debe ser un objeto por indicador histórico.")

    for nombre, ficha in historial.items():
        if not isinstance(nombre, str) or not isinstance(ficha, dict):
            raise TypeError("Cada indicador histórico debe tener una ficha.")

        if ficha.get("Estado") not in (
            "descartada",
            "reformulada",
            "sin actualización implementada",
        ):
            raise ValueError(f"Estado histórico inválido para {nombre}.")

        if not isinstance(ficha.get("Motivo"), str) or not ficha["Motivo"].strip():
            raise ValueError(f"Falta el motivo de {nombre}.")

        if not isinstance(ficha.get("Reemplazada"), bool):
            raise TypeError(f"Reemplazada debe ser un booleano en {nombre}.")

        for campo in (
            "Variables 2016",
            "Reemplazos",
            "Alternativas recopiladas",
            "Referencias",
        ):
            valores = ficha.get(campo)
            if not isinstance(valores, list) or any(
                not isinstance(valor, str) or not valor.strip() for valor in valores
            ):
                raise ValueError(
                    f"{campo} debe contener una lista de textos en {nombre}."
                )

        if ficha["Reemplazada"] != bool(ficha["Reemplazos"]):
            raise ValueError(f"Reemplazada no coincide con los reemplazos de {nombre}.")

        relacionados = {*ficha["Reemplazos"], *ficha["Alternativas recopiladas"]}
        if desconocidos := relacionados - variables.keys():
            raise ValueError(
                f"Referencias a variables desconocidas: {sorted(desconocidos)}"
            )


def cargar_clasificaciones(
    archivo: Path | None = ARCHIVO_CLASIFICACION,
) -> Clasificaciones:
    """
    Reunir anotaciones de indicadores y atributos comunales para los recolectores.

    Parameters
    ----------
    archivo : pathlib.Path or None, default=ARCHIVO_CLASIFICACION
        JSON compartido de clasificación. None desactiva su aplicación.

    Returns
    -------
    dict of str to dict
        Fichas por fuente e identificador. Un archivo ausente o inválido se rechaza.
    """
    if archivo is None:
        return {}

    registro = cargar_registro(archivo, exigir_metadatos=False)
    variables = cast(Clasificaciones, registro["variables"])
    comunales = cast(Clasificaciones, registro["datos_comunales"])
    return {
        **variables,
        **{
            clave: {
                **{campo: valor for campo, valor in ficha.items() if campo != "Nombre"},
                "Categoría": None,
                "Sentido": "neutro",
            }
            for clave, ficha in comunales.items()
        },
    }


def texto_base(valor: str | None) -> str | None:
    """Conservar el texto de origen y convertir las marcas de ausencia en nulos."""
    if valor is None or valor.strip().casefold() in ("", "nan", "none", "null"):
        return None

    return valor


def completar_metadatos(
    registro: dict[str, object], filas: Iterable[Mapping[str, str]]
) -> dict[str, object]:
    """
    Completar Nombre y Descripción mediante una unión exacta con las extracciones.

    Parameters
    ----------
    registro : dict
        Indicadores y datos comunales. Los textos existentes se conservan.
    filas : iterable of mapping
        Datos extraídos con ID Clasificación, Variable y Descripción, incluso
        si sus períodos no participan en el estudio anual.

    Returns
    -------
    dict
        Copia del registro con los campos ausentes o nulos completados.

    Raises
    ------
    ValueError
        Si falta un texto obligatorio, hay candidatos contradictorios o la ficha
        completada no cumple el esquema. No agrega variables ni clasificaciones.
    """
    metadatos: dict[str, dict[str, set[str]]] = {}
    for fila in filas:
        identidad = fila["ID Clasificación"]
        ficha_metadatos = metadatos.setdefault(
            identidad, {campo: set() for campo in CAMPOS_DESCRIPTIVOS}
        )
        for destino, origen in (("Nombre", "Variable"), ("Descripción", "Descripción")):
            valor = fila.get(origen)
            if valor is not None and valor.strip() and valor != "NaN":
                ficha_metadatos[destino].add(valor)

    actualizado = deepcopy(registro)
    for apartado in ("variables", "datos_comunales"):
        for identidad, ficha in cast(
            Clasificaciones, actualizado.get(apartado, {})
        ).items():
            for campo in CAMPOS_DESCRIPTIVOS:
                if ficha.get(campo) is not None:
                    continue

                candidatos = metadatos.get(identidad, {}).get(campo, set())
                if len(candidatos) != 1:
                    raise ValueError(
                        f"{campo} sin un valor de origen único para {identidad}."
                    )

                ficha[campo] = next(iter(candidatos))

            validar_ficha(ficha, identidad, comunal=apartado == "datos_comunales")

    return actualizado


def enriquecer_registro(
    registro: dict[str, object],
    filas: list[dict[str, str]],
    filas_icc: list[dict[str, str]],
) -> dict[str, object]:
    """
    Unir las decisiones manuales con metadatos de las observaciones para la salida.

    Parameters
    ----------
    registro : dict
        Registro manual validado. Se conserva sin modificaciones.
    filas : list of dict
        Observaciones de la matriz completa, enlazadas mediante ID Clasificación.
    filas_icc : list of dict
        Observaciones exportadas al ICC, con los nombres legibles definitivos.

    Returns
    -------
    dict
        Registro separado en variables y datos_comunales, con descripción,
        unidad, período, fuente y URL por ficha. Los indicadores usan Variable
        como título y los atributos comunales conservan Nombre. Los metadatos
        ausentes son None y los que tienen varios valores se conservan como
        listas ordenadas sin repeticiones.
        Incluye indicadores observados aún sin clasificación y variables
        registradas que carecen de observaciones para el año. Omite las
        anotaciones internas y el historial de variables desactualizadas.
    """
    registro = completar_metadatos(registro, filas)
    registro.pop("desactualizadas", None)
    campos = (
        "Variable",
        "Descripción",
        *CAMPOS_BASE,
        "Unidad",
        "Periodo",
        "Fuente",
        "URL Fuente",
    )
    metadatos: dict[str, dict[str, set[str]]] = {}
    for fila in filas:
        identidad = fila["ID Clasificación"]
        if identidad not in metadatos:
            metadatos[identidad] = {campo: set() for campo in campos}

        for campo in campos:
            valor = fila.get(campo)
            if campo in CAMPOS_BASE:
                valor = texto_base(valor)
            if valor and valor.strip() and valor != "NaN":
                metadatos[identidad][campo].add(valor)

    nombres_icc = {fila["ID Clasificación"]: fila["Variable"] for fila in filas_icc}
    clasificaciones = cast(Clasificaciones, registro["variables"])
    comunales = cast(Clasificaciones, registro.get("datos_comunales", {}))
    variables: dict[str, dict[str, object]] = {}
    datos_comunales: dict[str, dict[str, object]] = {}
    for identidad in sorted(
        clasificaciones.keys() | comunales.keys() | metadatos.keys()
    ):
        ficha: dict[str, object] = {}
        for campo in campos:
            valores = sorted(metadatos.get(identidad, {}).get(campo, set()))
            ficha[campo] = valores[0] if len(valores) == 1 else valores or None

        manual = comunales.get(
            identidad,
            clasificaciones.get(identidad, dict.fromkeys(CAMPOS_CLASIFICACION)),
        )
        nombre_manual = manual.get("Nombre ICC")
        if identidad in nombres_icc:
            ficha["Variable"] = nombres_icc[identidad]
        elif isinstance(nombre_manual, str) and nombre_manual.strip():
            ficha["Variable"] = nombre_manual

        ficha.update({k: v for k, v in manual.items() if k not in CAMPOS_INTERNOS})
        if identidad in comunales:
            ficha.pop("Variable")
            datos_comunales[identidad] = ficha
        else:
            variables[identidad] = ficha

    return {**registro, "variables": variables, "datos_comunales": datos_comunales}


def metadatos_variable(
    clasificaciones: Clasificaciones, conjunto: str, identificador: str
) -> FichaClasificacion:
    """
    Obtener las decisiones manuales mediante una coincidencia exacta.

    Parameters
    ----------
    clasificaciones : dict
        Fichas manuales indexadas por fuente:identificador.
    conjunto : str
        Fuente o conjunto de datos del indicador.
    identificador : str
        Identificador publicado del indicador.

    Returns
    -------
    dict of str to str or bool or None
        Decisiones registradas, o un diccionario vacío si la clave no existe.
    """
    ficha = clasificaciones.get(clave_variable(conjunto, identificador), {})

    return dict(ficha)


def identificadores_fuente(
    clasificaciones: Clasificaciones, conjunto: str
) -> tuple[str, ...]:
    """
    Obtener los identificadores canónicos de una fuente.

    Parameters
    ----------
    clasificaciones : dict
        Fichas manuales indexadas por fuente:identificador.
    conjunto : str
        Nombre canónico de la fuente cuya selección se consulta.

    Returns
    -------
    tuple of str
        Identificadores sin repeticiones, en el orden del registro.
    """
    prefijo = f"{conjunto}:"

    return tuple(
        clave.removeprefix(prefijo)
        for clave in clasificaciones
        if clave.startswith(prefijo)
    )


def anotaciones_csv(
    clasificaciones: Clasificaciones,
    conjunto: str,
    identificador: str,
    faltante: str = "NaN",
) -> dict[str, str]:
    """
    Preparar las decisiones manuales para unirlas a una fila de datos.

    Parameters
    ----------
    clasificaciones : dict
        Fichas manuales indexadas por fuente:identificador.
    conjunto : str
        Fuente o conjunto de datos del indicador.
    identificador : str
        Identificador publicado del indicador.
    faltante : str, default='NaN'
        Representación textual de los campos nulos.

    Returns
    -------
    dict of str to str
        Campos listos para el CSV, con booleanos expresados como true o false.
    """
    ficha = metadatos_variable(clasificaciones, conjunto, identificador)

    anotaciones: dict[str, str] = {}

    for campo, valor in ficha.items():
        if campo in CAMPOS_DESCRIPTIVOS:
            continue

        if valor is None:
            texto = faltante
        elif isinstance(valor, bool):
            texto = "true" if valor else "false"
        else:
            texto = valor

        anotaciones[campo] = texto

    return anotaciones
