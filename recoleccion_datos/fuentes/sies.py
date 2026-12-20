"""Agregar la matrícula universitaria publicada por SIES según la comuna de la sede."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from recoleccion_datos.infraestructura._archivos import (
    buscar_enlaces,
    descargar_archivo,
)
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    FuenteAusente,
    Observacion,
    guardar_observaciones,
    normalizar_texto,
)


def _abrir_csv(archivo: Path, ejecutable_tar: str) -> Path:
    """Leer ZIP y RAR anidado sin extraer rutas proporcionadas por el archivo."""
    with ZipFile(archivo) as comprimido:
        nombres = [
            nombre
            for nombre in comprimido.namelist()
            if nombre.lower().endswith((".csv", ".rar"))
        ]
        if len(nombres) != 1:
            raise ValueError("Se esperaba un único CSV o RAR de matrícula.")

        nombre = nombres[0]
        destino = archivo.with_suffix(".csv")
        if nombre.lower().endswith(".csv"):
            with comprimido.open(nombre) as contenido, destino.open("wb") as salida:
                shutil.copyfileobj(contenido, salida)

            return destino

        rar = archivo.with_suffix(".rar")

        with comprimido.open(nombre) as contenido, rar.open("wb") as salida:
            shutil.copyfileobj(contenido, salida)

    if shutil.which(ejecutable_tar) is None:
        raise FileNotFoundError(
            "Esta publicación necesita tar con soporte RAR (incluido en Windows)."
        )

    listado = subprocess.run(
        [ejecutable_tar, "-tf", str(rar)], check=True, capture_output=True, text=True
    )
    miembros = [
        nombre
        for nombre in listado.stdout.splitlines()
        if nombre.lower().endswith(".csv")
    ]
    if len(miembros) != 1:
        raise ValueError("El RAR no contiene un único CSV de matrícula.")

    with destino.open("wb") as salida:
        subprocess.run(
            [ejecutable_tar, "-xOf", str(rar), miembros[0]], stdout=salida, check=True
        )

    return destino


def convertir_matricula(archivo: Path, url: str, año: int) -> list[Observacion]:
    """
    Sumar matrícula de universidades por comuna de sede y nivel global.

    Parameters
    ----------
    archivo : pathlib.Path
        CSV agregado de matrícula publicado por SIES.
    url : str
        Archivo original.
    año : int
        Año de la matrícula.

    Returns
    -------
    list of Observacion
        Matrículas universitarias, separadas por nivel y sin tasas poblacionales.
    """
    bloques = []
    for bloque in pd.read_csv(
        archivo, sep=";", encoding="latin-1", dtype=str, chunksize=250000
    ):
        bloque.columns = [normalizar_texto(columna) for columna in bloque.columns]
        if "ano" not in bloque:
            raise ValueError("Falta el año de la matrícula SIES.")

        bloques.append(bloque.loc[bloque["ano"].eq(f"MAT_{año}")])

    datos = pd.concat(bloques, ignore_index=True)
    requeridas = {
        "ano",
        "comuna",
        "clasificacion institucion nivel 1",
        "nivel global",
        "total matricula",
    }
    if not requeridas.issubset(datos.columns):
        raise ValueError(f"Faltan encabezados SIES: {requeridas - set(datos.columns)}")

    datos = datos.loc[
        datos["clasificacion institucion nivel 1"]
        .map(normalizar_texto)
        .eq("universidades")
    ].copy()
    if datos.empty:
        raise FuenteAusente("El archivo no contiene matrícula del año solicitado.")

    datos["cantidad"] = pd.to_numeric(datos["total matricula"], errors="raise")
    if datos["cantidad"].isna().any() or datos["cantidad"].lt(0).any():
        raise ValueError("La matrícula contiene cantidades ausentes o negativas.")

    observaciones: list[Observacion] = []

    # Agrupamos por comuna de sede, que no equivale a residencia del estudiante
    for (comuna, nivel), grupo in datos.groupby(
        ["comuna", "nivel global"], dropna=False
    ):
        if pd.isna(comuna) or pd.isna(nivel):
            raise ValueError("Falta comuna de sede o nivel global.")

        identificador = re.sub(r"\W+", "_", normalizar_texto(str(nivel)))

        observaciones.append(
            Observacion(
                territorio=str(comuna),
                variable=f"Matrícula universitaria de {nivel}",
                valor=float(grupo["cantidad"].sum()),
                año=año,
                periodo=str(año),
                identificador=f"sies_matricula_universitaria_{identificador}",
                unidad="matrículas",
                fuente="SIES, Mi Futuro, Mineduc",
                url=url,
                descripcion="Comuna de la sede, no residencia del estudiante. Sin normalizar por población.",
            )
        )

    return observaciones


def recolectar_sies(
    configuracion: ConfiguracionFuente,
    url_pagina: str,
    año: int,
    ejecutable_tar: str,
) -> Path:
    """
    Descubrir la publicación anual y exportar matrícula universitaria por sede.

    Parameters
    ----------
    configuracion : ConfiguracionFuente
        Rutas y condiciones de red.
    url_pagina : str
        Página oficial de bases de matrícula.
    año : int
        Año que se selecciona de la publicación anual o, si no está disponible,
        de la publicación histórica.
    ejecutable_tar : str
        Herramienta local para publicaciones ZIP con RAR anidado.

    Returns
    -------
    pathlib.Path
        CSV de matrícula por comuna de sede y nivel.
    """
    pagina = descargar_archivo(url_pagina, "catalogo.html", configuracion)
    enlaces = buscar_enlaces(pagina, url_pagina, rf"/Matricula_{año}_WEB[^/]*\.zip$")
    if not enlaces:
        enlaces = buscar_enlaces(
            pagina, url_pagina, r"/Matricula_\d{4}_\d{4}_WEB[^/]*\.zip$"
        )

    if not enlaces:
        raise FuenteAusente(f"No se identificó una publicación para {año}.")

    if len(enlaces) != 1:
        raise ValueError(f"No se identificó una publicación única para {año}.")

    archivo = descargar_archivo(enlaces[0], f"matricula_{año}.zip", configuracion)
    csv = _abrir_csv(archivo, ejecutable_tar)

    return guardar_observaciones(
        convertir_matricula(csv, enlaces[0], año),
        configuracion,
        conjunto="sies",
        metadatos={"unidad_observada": "matrícula por sede, no personas residentes"},
    )
