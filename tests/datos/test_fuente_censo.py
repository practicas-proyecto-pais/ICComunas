"""Verificar viviendas de temporada y estados de ocupación del Censo."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from recoleccion_datos.fuentes.censo import _observaciones_viviendas, acumular_viviendas


def test_viviendas_separan_temporada_y_motivos_no_incluidos(tmp_path: Path) -> None:
    """Usar todas las particulares como denominador y solo 7 y 9 como desocupación específica."""
    archivo = tmp_path / "viviendas.zip"
    tabla = pd.DataFrame(
        {
            "comuna": [1101] * 8 + [15101],
            "p2_tipo_vivienda": [1] * 7 + [None, None],
            "p3b_estado_ocupacion": [1, 2, 6, 7, 8, 9, 10, None, None],
        }
    )

    with ZipFile(archivo, "w") as z:
        z.writestr("viviendas.csv", tabla.to_csv(sep=";", index=False, na_rep="NA"))

    conteos = acumular_viviendas(archivo, 2)

    pd.testing.assert_frame_equal(
        conteos, acumular_viviendas(archivo, 100), check_dtype=False
    )

    assert conteos.loc[1101, "viviendas_particulares"] == 7
    assert conteos.loc[1101, "otras_no_entrevista"] == 1

    filas = list(
        _observaciones_viviendas(
            conteos,
            {"01101": "Iquique", "15101": "Arica"},
            "https://ine.gob.cl/viviendas",
        )
    )
    iquique = {f.identificador: f.valor for f in filas if f.codigo == "01101"}

    assert iquique["censo_viviendas_desocupadas_sin_temporada"] == pytest.approx(
        200 / 7
    )
    assert iquique["censo_viviendas_temporada"] == pytest.approx(100 / 7)
    assert all(f.valor is None for f in filas if f.codigo == "15101")


def test_viviendas_rechazan_estados_desconocidos(tmp_path: Path) -> None:
    """Evitar convertir un estado particular desconocido en ausencia de desocupación."""
    archivo = tmp_path / "viviendas.zip"
    with ZipFile(archivo, "w") as z:
        z.writestr("v.csv", "comuna;p2_tipo_vivienda;p3b_estado_ocupacion\n1101;1;99\n")

    with pytest.raises(ValueError, match="desconocido"):
        acumular_viviendas(archivo, 10)
