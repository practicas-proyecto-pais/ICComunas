"""Extraer estadísticas comunales del SII con empresas e inscripciones en archivos separados."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterator
from io import TextIOWrapper
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
    normalizar_texto,
    numero_publicado,
)
from recoleccion_datos.preparacion.clasificacion import cargar_excepciones_temporales
from recoleccion_datos.preparacion.periodos import años_para_fuente


def _identificador(texto: str) -> str:
    """Convertir una etiqueta del SII en un identificador sin tildes ni separadores ambiguos."""
    return re.sub(r"[^a-z0-9]+", "_", normalizar_texto(texto)).strip("_")


def _empresas(archivo: Path, url: str, año_solicitado: int) -> Iterator[Observacion]:
    """Exportar los totales y los cinco tramos sin sumar clasificaciones distintas."""
    with ZipFile(archivo) as comprimido:
        # Conservamos los tramos por separado porque se solapan con los totales comunales
        for nombre in ("PUB_COMU.txt", "PUB_TRAM5COMU.txt"):
            with comprimido.open(nombre) as contenido:
                lector = csv.DictReader(
                    TextIOWrapper(contenido, encoding="utf-8-sig"), delimiter="\t"
                )

                for fila in lector:
                    año = int(fila["Año Comercial"])
                    if año != año_solicitado:
                        continue

                    comuna = fila["Comuna del domicilio o casa matriz"]
                    if normalizar_texto(comuna) == "sin informacion":
                        continue

                    tramo = next(
                        (
                            valor
                            for clave, valor in fila.items()
                            if "tramo" in clave.lower()
                        ),
                        "",
                    )

                    seleccionadas = (
                        {
                            "Número de empresas",
                            "Ventas anuales en UF",
                            "Número de trabajadores dependientes informados",
                            "Renta neta informada en UF",
                            "Trabajadores ponderados por meses trabajados",
                        }
                        if not tramo
                        else {"Número de empresas"}
                    )

                    for columna, texto in list(fila.items())[4:]:
                        if columna not in seleccionadas:
                            continue

                        if "tramo" in columna.lower():
                            continue

                        if columna.startswith(("Comuna", "Provincia", "Región")):
                            continue

                        valor = numero_publicado(texto)
                        sufijo = f" ({tramo})" if tramo else ""
                        if "UF" in columna:
                            unidad = "UF"
                        elif "trabajadores" in columna.lower():
                            unidad = "personas"
                        else:
                            unidad = "empresas"

                        yield Observacion(
                            territorio=comuna,
                            variable=columna + sufijo,
                            nombre_base=columna,
                            valor=valor,
                            año=año,
                            periodo=str(año),
                            identificador=f"sii_{_identificador(columna + sufijo)}",
                            unidad=unidad,
                            fuente="SII, estadísticas de empresas",
                            url=url,
                            estado="reservado_o_sin_dato"
                            if valor is None
                            else "preliminar",
                            descripcion="Domicilio o casa matriz tributaria. Los tramos se conservan separados.",
                        )


def _inscripciones(
    archivo: Path, url: str, año_solicitado: int
) -> Iterator[Observacion]:
    """Sumar géneros y rubros disjuntos conservando la categoría tributaria."""
    totales: dict[tuple[str, int, str], list[float | None]] = defaultdict(list)

    with (
        ZipFile(archivo) as comprimido,
        comprimido.open("PUB_primera_inscripcion.txt") as contenido,
    ):
        lector = csv.DictReader(
            TextIOWrapper(contenido, encoding="cp1252"), delimiter="\t"
        )

        for fila in lector:
            if not any(fila.values()):
                continue

            año = int(fila["Año Comercial"])
            if año != año_solicitado:
                continue

            comuna = fila["Comuna"]
            if normalizar_texto(comuna) == "sin informacion":
                continue

            clave = (comuna, año, fila["Categoría tributaria"])
            totales[clave].append(numero_publicado(fila["Número"]))

    for (comuna, año, categoria), valores in sorted(totales.items()):
        valor = (
            None
            if None in valores
            else sum(item for item in valores if item is not None)
        )
        yield Observacion(
            territorio=comuna,
            variable=f"Primeras inscripciones de actividades, categoría tributaria {categoria}",
            valor=valor,
            año=año,
            periodo=str(año),
            identificador=f"sii_primeras_inscripciones_categoria_{categoria}",
            unidad="contribuyentes",
            fuente="SII, ciclo de vida del contribuyente",
            url=url,
            estado="reservado_o_sin_dato" if valor is None else "observado",
            descripcion="Primera inscripción, no equivale a empresa activa. Sin normalizar por población.",
        )


def _innovacion(archivo: Path, url: str, año: int) -> Iterator[Observacion]:
    """Calcular la proporción de empresas informáticas y de I+D sin imputar reservas."""
    codigos = {"620100", "620200", "620900", "631100", "631200", "721000", "722000"}
    totales: dict[str, float | None] = {}
    seleccionadas: dict[str, list[float | None]] = defaultdict(list)
    with ZipFile(archivo) as comprimido:
        with comprimido.open("PUB_COMU.txt") as contenido:
            lector = csv.DictReader(
                TextIOWrapper(contenido, encoding="utf-8-sig"), delimiter="\t"
            )
            for fila in lector:
                if fila["Año Comercial"] == str(año):
                    totales[fila["Comuna del domicilio o casa matriz"]] = (
                        numero_publicado(fila["Número de empresas"])
                    )

        with comprimido.open("PUB_COMUACT.txt") as contenido:
            lector = csv.DictReader(
                TextIOWrapper(contenido, encoding="utf-8-sig"), delimiter="\t"
            )
            for fila in lector:
                if (
                    fila["Año Comercial"] == str(año)
                    and fila["Actividad económica"].split(" - ")[0] in codigos
                ):
                    seleccionadas[fila["Comuna del domicilio o casa matriz"]].append(
                        numero_publicado(fila["Número de empresas"])
                    )

    for comuna, valores in sorted(seleccionadas.items()):
        if normalizar_texto(comuna) == "sin informacion":
            continue

        total = totales.get(comuna)
        numerador = (
            None if None in valores else sum(v for v in valores if v is not None)
        )
        porcentaje = (
            100 * numerador / total
            if numerador is not None and total is not None and total > 0
            else None
        )
        yield Observacion(
            territorio=comuna,
            variable="Empresas de informática e I+D respecto del total de empresas",
            valor=porcentaje,
            año=año,
            periodo=str(año),
            identificador="sii_empresas_informatica_id_porcentaje",
            unidad="porcentaje",
            fuente="SII, estadísticas de empresas",
            url=url,
            url_institucion="https://www.sii.cl/sobre_el_sii/estadisticas_de_empresas.html",
            estado="reservado_o_sin_dato" if porcentaje is None else "calculado",
            descripcion=(
                "100 por empresas de las actividades 620100, 620200, 620900, 631100, "
                "631200, 721000 y 722000 dividido por el total comunal. Domicilio "
                "tributario. Aproximación a especialización en actividades intensivas "
                "en conocimiento, sin acreditar innovación efectiva. Las reservas "
                "invalidan el numerador y las comunas sin filas seleccionadas se omiten."
            ),
            notas=f"Empresas seleccionadas: {numerador}. Total de empresas: {total}.",
        )


def _conteos_rubros(
    archivo: Path, año: int
) -> tuple[dict[str, list[float | None]], dict[str, list[dict[str, str]]]]:
    """Leer totales y todos los rubros de la misma publicación y año comercial."""
    totales: dict[str, list[float | None]] = defaultdict(list)
    rubros: dict[str, list[dict[str, str]]] = defaultdict(list)
    with ZipFile(archivo) as comprimido:
        for nombre in ("PUB_COMU.txt", "PUB_COMURUBR.txt"):
            with comprimido.open(nombre) as contenido:
                lector = csv.DictReader(
                    TextIOWrapper(contenido, encoding="utf-8-sig"), delimiter="\t"
                )
                for fila in lector:
                    comuna = fila["Comuna del domicilio o casa matriz"]
                    if (
                        fila["Año Comercial"] != str(año)
                        or normalizar_texto(comuna) == "sin informacion"
                    ):
                        continue

                    if nombre == "PUB_COMU.txt":
                        totales[comuna].append(
                            numero_publicado(fila["Número de empresas"])
                        )
                    else:
                        rubros[comuna].append(fila)

    return totales, rubros


def _cierre_rubros(
    totales: list[float | None], filas: list[dict[str, str]]
) -> tuple[bool, str]:
    """Exigir conteos enteros únicos y cierre exacto, incluido el rubro Sin información."""
    if len(totales) != 1 or totales[0] is None:
        return False, "Total comunal ausente, reservado o repetido."

    total = totales[0]
    if total < 0 or not total.is_integer():
        return False, "Total comunal negativo o no entero."

    codigos = [f["Rubro económico"].partition(" - ")[0] for f in filas]
    if len(codigos) != len(set(codigos)):
        return False, "Rubros repetidos."

    valores = [numero_publicado(f["Número de empresas"]) for f in filas]
    if any(v is None or v < 0 or not v.is_integer() for v in valores):
        return False, "Conteo de empresas reservado, ausente, negativo o no entero."

    suma = sum(v for v in valores if v is not None)
    detalle = f"PUB_COMU.txt: {total:g} empresas. Suma de todos los rubros de PUB_COMURUBR.txt, incluido Sin información: {suma:g}."
    if total != suma:
        return False, f"El total comunal no cierra. {detalle}"

    return True, detalle


def _observacion_rubro(
    comuna: str,
    codigo: str,
    valor: float | None,
    año: int,
    url: str,
    estado: str,
    notas: str,
    nombre_base: str | None = None,
) -> Observacion:
    """Conservar la identidad del rubro y documentar el origen del conteo empresarial."""
    definiciones = {
        "I": (
            "Actividades de alojamiento y de servicio de comidas",
            "sii_empresas_alojamiento_comidas",
        ),
        "J": ("Información y comunicaciones", "sii_empresas_rubro_j"),
        "M": (
            "Actividades profesionales, científicas y técnicas",
            "sii_empresas_rubro_m",
        ),
    }
    rubro, identificador = definiciones[codigo]
    return Observacion(
        territorio=comuna,
        variable=f"Empresas de {rubro.lower()}",
        nombre_base=nombre_base,
        valor=valor,
        año=año,
        periodo=str(año),
        identificador=identificador,
        unidad="empresas",
        fuente="SII, estadísticas de empresas",
        url=url,
        url_institucion="https://www.sii.cl/sobre_el_sii/estadisticas_de_empresas.html",
        estado=estado,
        descripcion=f"Número de empresas del rubro {codigo}, {rubro}, por comuna del domicilio o casa matriz y año comercial.",
        notas=notas,
    )


def _rubros_empresas(
    archivo: Path, url: str, año: int, codigos: tuple[str, ...] = ("I", "J", "M")
) -> Iterator[Observacion]:
    """Deducir ceros de rubros omitidos solo cuando cierran los conteos de la comuna."""
    totales, rubros = _conteos_rubros(archivo, año)
    for comuna in sorted(totales.keys() | rubros.keys()):
        filas = rubros.get(comuna, [])
        cierra, detalle = _cierre_rubros(totales.get(comuna, []), filas)
        presentes = set()
        for fila in filas:
            codigo, _, rotulo = fila["Rubro económico"].partition(" - ")
            if codigo not in codigos:
                continue

            presentes.add(codigo)
            valor = numero_publicado(fila["Número de empresas"])
            observacion = _observacion_rubro(
                comuna,
                codigo,
                valor,
                año,
                url,
                "reservado_o_sin_dato" if valor is None else "preliminar",
                "Tabla PUB_COMURUBR.txt. Se conservan las omisiones y reservas tributarias.",
                nombre_base=fila["Rubro económico"],
            )
            if normalizar_texto(rotulo) != normalizar_texto(
                observacion.variable.removeprefix("Empresas de ")
            ):
                raise ValueError(
                    f"Definición de rubro SII modificada: {codigo}, {rotulo}"
                )

            yield observacion

        for codigo in codigos:
            if codigo in presentes:
                continue

            notas = (
                f"Cero deducido por cierre del total comunal. Rubro {codigo} sin fila publicada. {detalle}"
                if cierra
                else f"Rubro {codigo} sin fila publicada, conservado como no observado. {detalle}"
            )
            yield _observacion_rubro(
                comuna,
                codigo,
                0.0 if cierra else None,
                año,
                url,
                "cero_por_cierre" if cierra else "sin_cierre",
                notas,
            )


def _indicadores_empresas(archivo: Path, url: str, año: int) -> Iterator[Observacion]:
    """Reunir estadísticas generales, especialización informática y rubros I, J y M."""
    yield from _empresas(archivo, url, año)
    yield from _innovacion(archivo, url, año)
    yield from _rubros_empresas(archivo, url, año)


def recolectar_sii(
    configuracion: ConfiguracionFuente,
    url_empresas: str,
    url_inscripciones: str,
    año: int,
) -> tuple[Path, Path]:
    """
    Descargar los archivos abiertos del SII y exportar sus estadísticas comunales.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de red.
    url_empresas, url_inscripciones : str
        Archivos ZIP publicados en las páginas oficiales del SII.
    año : int
        Año comercial principal. Las excepciones declaradas permiten leer
        años auxiliares del mismo ZIP para conservar insumos compatibles.

    Returns
    -------
    tuple of pathlib.Path
        CSV de empresas por comuna y tramo, y de primeras inscripciones.
    """
    empresas = descargar_archivo(url_empresas, "empresas.zip", configuracion)
    inscripciones = descargar_archivo(
        url_inscripciones, "inscripciones.zip", configuracion
    )

    notas = {
        "limitaciones": [
            "La unidad geográfica es el domicilio tributario, no la residencia del trabajador.",
            "No se imputan reservas tributarias ni se confunden con cero.",
            "Las tasas por habitante se calculan después de homologar CUT y períodos compatibles.",
            "La definición SII de empresa no se limita a contribuyentes de primera categoría.",
        ],
    }

    adicionales = años_para_fuente(
        año, cargar_excepciones_temporales(configuracion.archivo_clasificacion), "sii"
    )
    años = [año, *sorted(adicionales)]
    return (
        guardar_observaciones(
            chain.from_iterable(
                _indicadores_empresas(empresas, url_empresas, periodo)
                for periodo in años
            ),
            configuracion,
            "empresas",
            notas,
            conjunto="sii/empresas",
        ),
        guardar_observaciones(
            chain.from_iterable(
                _inscripciones(inscripciones, url_inscripciones, periodo)
                for periodo in años
            ),
            configuracion,
            "inscripciones",
            notas,
            conjunto="sii/inscripciones",
        ),
    )
