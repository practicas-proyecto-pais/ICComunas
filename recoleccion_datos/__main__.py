"""Descargar desde la raíz los datos comunales del año indicado."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # La ejecución del directorio requiere que su paquete se importe desde la raíz
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recoleccion_datos.recoleccion import recolectar_datos


def main(argumentos: Sequence[str] | None = None) -> int:
    """
    Ejecutar la recolección con un único argumento anual y log en consola.

    Parameters
    ----------
    argumentos : sequence of str, optional
        Argumentos de la CLI. None utiliza los del proceso actual.

    Returns
    -------
    int
        Cero después de guardar correctamente los resultados.
    """
    parser = argparse.ArgumentParser(prog="uv run python recoleccion_datos")
    parser.add_argument("año", type=int, help="Año del estudio, por ejemplo 2024")
    opciones = parser.parse_args(argumentos)
    if not 1 <= opciones.año <= 9999:
        parser.error("Indique un año entre 1 y 9999.")

    logging.basicConfig(
        level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(message)s"
    )
    matriz = recolectar_datos(opciones.año)
    print(matriz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
