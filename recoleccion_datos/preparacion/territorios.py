"""Homologar las unidades comunales con el diccionario territorial del Censo 2024."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from recoleccion_datos.infraestructura.observaciones import normalizar_texto

ARCHIVO_CATALOGO = "catalogo_comunas_2024.csv"
ARCHIVO_EQUIVALENCIAS = "equivalencias_comunas.csv"
COLUMNAS_TERRITORIALES = (
    "CUT homologado",
    "Comuna homologada",
    "Código región",
    "Región",
)
URL_CATALOGO = "https://censo2024.ine.gob.cl/wp-content/uploads/2025/12/diccionario_variables_censo2024.xlsx"


class CatalogoComunas:
    """
    Resolver nombres y códigos publicados y registrar la cobertura de la matriz.

    Parameters
    ----------
    directorio : pathlib.Path
        Carpeta que contiene el catálogo censal y las equivalencias revisadas.

    Attributes
    ----------
    comunas, nombres : dict
        Fichas por CUT y correspondencia de nombres normalizados con CUT.
    equivalencias : dict
        Correspondencias explícitas por conjunto, nombre y código publicados.
    cobertura, pendientes : collections.Counter
        Conteos de observaciones homologadas y correspondencias pendientes.
    """

    comunas: dict[str, dict[str, str]]
    nombres: dict[str, str]
    equivalencias: dict[tuple[str, str, str], str]
    cobertura: Counter[str]
    pendientes: Counter[tuple[str, str, str, str]]

    def __init__(self, directorio: Path) -> None:
        """Leer las dos tablas de referencia de una misma extracción."""
        self.comunas = {}
        self.nombres = {}
        self.equivalencias = {}
        self.cobertura = Counter()
        self.pendientes = Counter()

        with (directorio / ARCHIVO_CATALOGO).open(
            encoding="utf-8", newline=""
        ) as archivo:
            for fila in csv.DictReader(archivo):
                cut = fila["CUT homologado"]
                nombre = normalizar_texto(fila["Comuna homologada"])
                if (
                    len(cut) != 5
                    or not cut.isdigit()
                    or cut[:2] != fila["Código región"]
                    or not nombre
                    or not fila["Región"]
                    or cut in self.comunas
                    or nombre in self.nombres
                ):
                    raise ValueError(
                        f"Entrada ambigua o inválida en el catálogo territorial: {fila}"
                    )

                self.comunas[cut] = {
                    campo: fila[campo] for campo in COLUMNAS_TERRITORIALES
                }
                self.nombres[nombre] = cut

        with (directorio / ARCHIVO_EQUIVALENCIAS).open(
            encoding="utf-8", newline=""
        ) as archivo:
            for fila in csv.DictReader(archivo):
                nombre = normalizar_texto(fila["Unidad Territorial"])
                codigo = fila["Código CUT"]
                clave = fila["Conjunto de datos"], nombre, codigo
                cut = fila["CUT homologado"]
                if (
                    clave in self.equivalencias
                    or cut not in self.comunas
                    or self.nombres.get(nombre, cut) != cut
                    or (codigo in self.comunas and codigo != cut)
                    or not fila["Referencia"]
                ):
                    raise ValueError(
                        f"Equivalencia territorial ambigua o sin respaldo: {fila}"
                    )

                self.equivalencias[clave] = cut

    def homologar(
        self, conjunto: str, nombre: str, codigo: str, nivel: str
    ) -> dict[str, str]:
        """
        Asignar los cuatro metadatos cuando se puede identificar una comuna.

        Parameters
        ----------
        conjunto : str
            Fuente o tabla con la que consultar las equivalencias revisadas.
        nombre, codigo : str
            Rótulo y CUT publicados, con NaN como código ausente.
        nivel : str
            Nivel territorial declarado por la fuente.

        Returns
        -------
        dict of str to str
            CUT, comuna y región homologados. Los cuatro valores son NaN
            cuando la correspondencia queda pendiente, sin inferir equivalencias.
        """
        rotulo = normalizar_texto(nombre)
        cut = self.nombres.get(rotulo)
        motivo = "nombre_sin_correspondencia"
        if nivel.strip().casefold() not in ("comuna", "municipalidad"):
            cut = None
            motivo = "nivel_territorial"
        elif (conjunto, rotulo, codigo) in self.equivalencias:
            cut = self.equivalencias[conjunto, rotulo, codigo]
        elif codigo != "NaN" and codigo != cut:
            cut = None
            motivo = "codigo_y_nombre_sin_correspondencia"

        if cut is None:
            self.pendientes[conjunto, nombre, codigo, motivo] += 1
            return dict.fromkeys(COLUMNAS_TERRITORIALES, "NaN")

        self.cobertura[cut] += 1
        return self.comunas[cut]

    def resumen(self) -> dict[str, object]:
        """
        Contar comunas distintas, filas homologadas y rótulos pendientes por fuente.

        Returns
        -------
        dict
            Referencia territorial, cobertura y casos pendientes para la configuración.
        """
        return {
            "año_referencia": 2024,
            "fuente": URL_CATALOGO,
            "comunas": len(self.cobertura),
            "filas_homologadas": self.cobertura.total(),
            "filas_pendientes": self.pendientes.total(),
            "pendientes": [
                {
                    "conjunto": conjunto,
                    "territorio": nombre,
                    "codigo": codigo,
                    "motivo": motivo,
                    "filas": filas,
                }
                for (conjunto, nombre, codigo, motivo), filas in sorted(
                    self.pendientes.items()
                )
            ],
        }
