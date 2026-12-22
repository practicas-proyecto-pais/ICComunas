"""Calcular indicadores comunales de personas y viviendas desde microdatos del Censo."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import pandas as pd
from openpyxl import load_workbook

from recoleccion_datos.infraestructura._archivos import descargar_archivo
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
)


def _acumular_bloque(
    datos: pd.DataFrame, niveles_profesionales: tuple[int, ...]
) -> pd.DataFrame:
    """Contar universos válidos y registrar la supresión de edad sin imputarla."""
    edad_laboral = datos["edad_quinquenal"].ge(15)
    fuerza_trabajo = datos["sit_fuerza_trabajo"].isin([1, 2]) & edad_laboral
    ocupados = datos["sit_fuerza_trabajo"].eq(1) & edad_laboral
    escolaridad_valida = fuerza_trabajo & datos["escolaridad"].between(0, 24)
    educacion_valida = ocupados & datos["cine11"].between(1, 12)
    residencia_valida = datos["p24_lug_resid5"].isin([2, 3, 4])
    profesional = datos["cine11"].isin(niveles_profesionales)

    conteos = pd.DataFrame(
        {
            "comuna": datos["comuna"],
            "personas_15_mas": edad_laboral.astype(int),
            "fuerza_trabajo": fuerza_trabajo.astype(int),
            "escolaridad_suma": datos["escolaridad"].where(escolaridad_valida, 0),
            "escolaridad_validos": escolaridad_valida.astype(int),
            "ocupados_educacion_valida": educacion_valida.astype(int),
            "ocupados_postgrado": (ocupados & datos["cine11"].isin([10, 11])).astype(
                int
            ),
            "profesionales_25_35": (profesional & datos["edad"].between(25, 35)).astype(
                int
            ),
            "edad_suprimida": datos["edad"].eq(-66).astype(int),
            "residencia_2019_valida": residencia_valida.astype(int),
            "migrantes_internos": datos["p24_lug_resid5"].eq(3).astype(int),
        }
    )

    return conteos.groupby("comuna").sum()


def acumular_microdatos(
    archivo: Path,
    tamaño_bloque: int,
    niveles_profesionales: tuple[int, ...],
) -> pd.DataFrame:
    """
    Procesar personas por bloques sin cargar todo el censo en memoria.

    Parameters
    ----------
    archivo : pathlib.Path
        ZIP oficial de personas.
    tamaño_bloque : int
        Número máximo de personas por bloque.
    niveles_profesionales : tuple of int
        Códigos cine11 del logro educativo considerado profesional.

    Returns
    -------
    pandas.DataFrame
        Sumas y denominadores válidos por CUT, incluidos controles de supresión.
    """
    if tamaño_bloque <= 0 or not niveles_profesionales:
        raise ValueError(
            "Se requiere un bloque positivo y niveles educativos explícitos."
        )

    columnas = [
        "comuna",
        "edad",
        "edad_quinquenal",
        "escolaridad",
        "cine11",
        "sit_fuerza_trabajo",
        "p24_lug_resid5",
    ]
    acumulado = pd.DataFrame()

    with ZipFile(archivo) as comprimido:
        nombres = [
            nombre
            for nombre in comprimido.namelist()
            if nombre.lower().endswith(".csv")
        ]
        if len(nombres) != 1:
            raise ValueError("Se esperaba un CSV de personas en el ZIP censal.")

        with comprimido.open(nombres[0]) as contenido:
            bloques = pd.read_csv(
                contenido,
                sep=";",
                usecols=columnas,
                chunksize=tamaño_bloque,
                na_values=["NA"],
            )

            for bloque in bloques:
                conteos = _acumular_bloque(bloque, niveles_profesionales)
                acumulado = acumulado.add(conteos, fill_value=0)

    if acumulado.empty:
        raise ValueError("El archivo de personas está vacío.")

    return acumulado


def _nombres_comunas(diccionario: Path) -> dict[str, str]:
    """Relacionar códigos CUT y nombres comunales del diccionario censal."""
    libro = load_workbook(diccionario, read_only=True, data_only=True)
    nombres: dict[str, str] = {}

    try:
        for fila in libro["codigos_territoriales"].iter_rows(values_only=True):
            if isinstance(fila[0], (int, float)) and 1000 <= fila[0] <= 99999:
                nombres[str(int(fila[0])).zfill(5)] = str(fila[2])
    finally:
        libro.close()

    return nombres


def acumular_viviendas(archivo: Path, tamaño_bloque: int) -> pd.DataFrame:
    """Contar viviendas particulares y motivos de desocupación por comuna y bloques."""
    if tamaño_bloque <= 0:
        raise ValueError("El tamaño de bloque debe ser positivo.")

    acumulado = pd.DataFrame()
    with ZipFile(archivo) as comprimido:
        nombres = [n for n in comprimido.namelist() if n.lower().endswith(".csv")]
        if len(nombres) != 1:
            raise ValueError("Se esperaba un CSV de viviendas en el ZIP censal.")

        with comprimido.open(nombres[0]) as contenido:
            bloques = pd.read_csv(
                contenido,
                sep=";",
                chunksize=tamaño_bloque,
                usecols=["comuna", "p2_tipo_vivienda", "p3b_estado_ocupacion"],
                na_values=["NA"],
            )
            for datos in bloques:
                particulares = datos["p2_tipo_vivienda"].between(1, 9)
                estado = datos["p3b_estado_ocupacion"]
                if (particulares & ~estado.isin([1, 2, 6, 7, 8, 9, 10])).any():
                    raise ValueError(
                        "Estado de ocupación particular ausente o desconocido."
                    )

                conteos = (
                    pd.DataFrame(
                        {
                            "comuna": datos["comuna"],
                            "viviendas_particulares": particulares.astype(int),
                            "venta_arriendo": (particulares & estado.eq(7)).astype(int),
                            "temporada": (particulares & estado.eq(8)).astype(int),
                            "abandonadas": (particulares & estado.eq(9)).astype(int),
                            "otra_desocupacion": (particulares & estado.eq(10)).astype(
                                int
                            ),
                            "otras_no_entrevista": (particulares & estado.eq(6)).astype(
                                int
                            ),
                        }
                    )
                    .groupby("comuna")
                    .sum()
                )
                acumulado = acumulado.add(conteos, fill_value=0)

    if acumulado.empty:
        raise ValueError("El archivo de viviendas está vacío.")

    return acumulado


def _observaciones_viviendas(
    conteos: pd.DataFrame, nombres: dict[str, str], url: str
) -> Iterator[Observacion]:
    """Separar desocupación por venta o abandono de la vivienda de temporada."""
    definiciones = (
        (
            "censo_viviendas_desocupadas_sin_temporada",
            "Viviendas en venta, arriendo o abandonadas",
            ("venta_arriendo", "abandonadas"),
        ),
        ("censo_viviendas_temporada", "Viviendas de temporada", ("temporada",)),
    )
    for codigo, fila in conteos.iterrows():
        cut = str(int(cast(int, codigo))).zfill(5)
        if cut not in nombres:
            raise ValueError(f"El diccionario no contiene la comuna {cut}.")

        total = float(fila["viviendas_particulares"])
        for identificador, nombre, componentes in definiciones:
            numerador = sum(float(fila[c]) for c in componentes)
            yield Observacion(
                territorio=nombres[cut],
                codigo=cut,
                variable=nombre,
                valor=100 * numerador / total if total > 0 else None,
                año=2024,
                periodo="2024",
                identificador=identificador,
                unidad="porcentaje",
                fuente="INE, elaboración sobre viviendas del Censo 2024",
                url=url,
                estado="calculado" if total > 0 else "sin_denominador",
                descripcion=f"Cien por {', '.join(componentes)} dividido por viviendas particulares del mismo CUT. Categorías publicadas en p3b_estado_ocupacion.",
                notas=f"Numerador: {numerador}. Viviendas particulares: {total}. Componentes: {componentes}. Se excluyen del numerador otras razones de no entrevista y otras razones de desocupación.",
            )


def _definiciones_indicadores() -> tuple[tuple[str, str, str, str, int, str, str], ...]:
    """Definir nombre y componentes de cada indicador censal."""
    return (
        (
            "censo_escolaridad_fuerza_trabajo",
            "Escolaridad de la fuerza de trabajo",
            "escolaridad_suma",
            "escolaridad_validos",
            1,
            "años",
            (
                "Promedio de años de escolaridad de las personas ocupadas o desocupadas "
                "de 15 años o más con escolaridad informada entre 0 y 24 años."
            ),
        ),
        (
            "censo_profesionales_25_35",
            "Profesionales de 25 a 35 años respecto de personas de 15 años o más",
            "profesionales_25_35",
            "personas_15_mas",
            100,
            "porcentaje",
            (
                "Porcentaje de personas de 25 a 35 años con nivel educativo CINE 9, 10 u 11 "
                "respecto de la población de 15 años o más. El valor queda ausente "
                "si se suprimieron edades exactas en la comuna."
            ),
        ),
        (
            "censo_ocupados_postgrado",
            "Ocupados con logro educativo de maestría o doctorado",
            "ocupados_postgrado",
            "ocupados_educacion_valida",
            100,
            "porcentaje",
            (
                "Porcentaje de personas ocupadas con maestría o doctorado entre las "
                "personas ocupadas de 15 años o más con nivel educativo válido."
            ),
        ),
        (
            "censo_migracion_interna",
            "Migrantes internos recientes entre residentes con residencia 2019 informada",
            "migrantes_internos",
            "residencia_2019_valida",
            100,
            "porcentaje",
            (
                "Porcentaje de personas que vivían en otra comuna de Chile en abril "
                "de 2019 entre quienes informaron su lugar de residencia en esa fecha."
            ),
        ),
    )


def _observaciones(
    conteos: pd.DataFrame, nombres: dict[str, str], url: str
) -> Iterator[Observacion]:
    """Calcular los indicadores comunales desde los conteos, respetando datos suprimidos."""
    for codigo, fila in conteos.iterrows():
        cut = str(int(cast(int, codigo))).zfill(5)
        if cut not in nombres:
            raise ValueError(f"El diccionario no contiene la comuna {cut}.")

        for (
            identificador,
            nombre,
            numerador,
            denominador,
            factor,
            unidad,
            descripcion,
        ) in _definiciones_indicadores():
            # Conservamos el cruce 25–35 como faltante cuando hay edades anonimizadas
            suprimido = (
                identificador == "censo_profesionales_25_35"
                and fila["edad_suprimida"] > 0
            )
            valor = (
                float(fila[numerador] / fila[denominador] * factor)
                if fila[denominador] > 0 and not suprimido
                else None
            )
            if suprimido:
                estado = "edad_anonimizada"
            elif valor is not None:
                estado = "calculado"
            else:
                estado = "sin_denominador"

            yield Observacion(
                territorio=nombres[cut],
                codigo=cut,
                variable=nombre,
                valor=valor,
                año=2024,
                periodo="2024",
                identificador=identificador,
                unidad=unidad,
                fuente="INE, elaboración sobre microdatos Censo 2024",
                url=url,
                estado=estado,
                descripcion=descripcion,
            )


def recolectar_censo(
    configuracion: ConfiguracionFuente,
    url_personas: str,
    url_diccionario: str,
    url_viviendas: str,
    tamaño_bloque: int,
    niveles_profesionales: tuple[int, ...],
) -> Path:
    """
    Descargar personas y viviendas para obtener indicadores comunales comparables.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de red.
    url_personas, url_diccionario, url_viviendas : str
        ZIP de personas, diccionario oficial y ZIP de viviendas.
    tamaño_bloque : int
        Registros de personas o viviendas procesados simultáneamente.
    niveles_profesionales : tuple of int
        Códigos cine11 considerados profesionales, documentados en la salida.

    Returns
    -------
    pathlib.Path
        CSV de indicadores, con conteos auxiliares en un archivo separado.
    """
    personas = descargar_archivo(url_personas, "personas.zip", configuracion)
    diccionario = descargar_archivo(url_diccionario, "diccionario.xlsx", configuracion)
    viviendas = descargar_archivo(url_viviendas, "viviendas.zip", configuracion)

    conteos = acumular_microdatos(personas, tamaño_bloque, niveles_profesionales)
    nombres = _nombres_comunas(diccionario)
    conteos_viviendas = acumular_viviendas(viviendas, tamaño_bloque)

    destino = guardar_observaciones(
        chain(
            _observaciones(conteos, nombres, url_personas),
            _observaciones_viviendas(conteos_viviendas, nombres, url_viviendas),
        ),
        configuracion,
        conjunto="censo",
        metadatos={
            "niveles_profesionales_cine11": niveles_profesionales,
            "postgrado_cine11": [10, 11],
            "edad_minima_laboral": 15,
            "limitaciones": [
                "El logro educativo no equivale a ocupación profesional ni a posesión de un título específico.",
                "No se reconstruyen edades suprimidas ni se estima la banda 25-35 en esas comunas.",
                "p40_cise_rec no distingue empleadores de otros independientes.",
                "Los promedios y porcentajes usan los denominadores válidos indicados, sin factores de expansión.",
            ],
        },
    )

    conteos.to_csv(
        configuracion.directorio_salida / "conteos_cobertura.csv",
        index_label="Código CUT",
    )
    conteos_viviendas.to_csv(
        configuracion.directorio_salida / "conteos_viviendas.csv",
        index_label="Código CUT",
    )

    return destino
