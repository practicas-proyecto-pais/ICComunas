"""Comprobar fiscalización DAI, clasificación y ajuste presupuestario municipal."""

from pathlib import Path

import pandas as pd
import pytest

from recoleccion_datos.fuentes.cplt import convertir_dai
from recoleccion_datos.preparacion.clasificacion import cargar_clasificaciones
from recoleccion_datos.preparacion.gestion_municipal import (
    DESVIACION,
    EJECUCION,
    indicadores_gestion,
)
from recoleccion_datos.preparacion.periodos import incluye_año
from tests.datos.conftest import fila_homologada

# isort: split


def _fila_dai(**cambios: object) -> dict[str, object]:
    """Representar los conteos oficiales del resumen de fiscalización."""
    return {
        "Cod_PT": "MU112",
        "Organismo": "Municipalidad de Iquique",
        "N° total de SAI": 30,
        "N° casos sin respuesta": 3,
        "N° casos respuesta fuera de plazo": 6,
        **cambios,
    }


def test_dai_usa_conteos_y_conserva_periodo_parcial(tmp_path: Path) -> None:
    """Usar la suma de infracciones y excluir corporaciones sin asignarles una comuna."""
    archivo = tmp_path / "dai.xlsx"
    pd.DataFrame(
        [
            _fila_dai(),
            _fila_dai(Cod_PT="CM112", Organismo="Corporación de Iquique"),
            _fila_dai(
                Cod_PT="MU210", Organismo="Municipalidad de I. Municipalidad de Penco"
            ),
        ]
    ).to_excel(archivo, sheet_name="TABLA RESUMEN", index=False)

    filas = convertir_dai(archivo, 2024, "https://www.consejotransparencia.cl/dai.xlsx")

    assert [(f.territorio, f.valor) for f in filas] == [("Iquique", 30), ("Penco", 30)]
    assert all(f.periodo == "2024-01-01/2024-09-30" for f in filas)
    assert incluye_año(filas[0].periodo, 2024)


@pytest.mark.parametrize(
    "cambio",
    [
        {"N° total de SAI": -1},
        {"N° casos sin respuesta": 1.5},
        {"N° casos sin respuesta": 30},
    ],
)
def test_dai_rechaza_conteos_inconsistentes(
    tmp_path: Path, cambio: dict[str, object]
) -> None:
    """Rechazar fracciones, negativos y sumas superiores al total observado."""
    archivo = tmp_path / "dai.xlsx"
    pd.DataFrame([_fila_dai(**cambio)]).to_excel(
        archivo, sheet_name="TABLA RESUMEN", index=False
    )

    with pytest.raises(ValueError):
        convertir_dai(archivo, 2024, "https://example.org/dai")


@pytest.mark.parametrize(
    "total,sin_respuesta,esperado", [(0, 0, None), (30, "*", None), (30, 0, 0)]
)
def test_dai_distingue_ceros_y_ausencias(
    tmp_path: Path, total: int, sin_respuesta: object, esperado: float | None
) -> None:
    """Conservar cero observado y producir faltantes ante un denominador nulo o reserva."""
    archivo = tmp_path / "dai.xlsx"
    pd.DataFrame(
        [
            _fila_dai(
                **{
                    "N° total de SAI": total,
                    "N° casos sin respuesta": sin_respuesta,
                    "N° casos respuesta fuera de plazo": 0,
                }
            )
        ]
    ).to_excel(archivo, sheet_name="TABLA RESUMEN", index=False)

    assert convertir_dai(archivo, 2024, "https://example.org/dai")[0].valor == esperado


def test_dai_rechaza_codigo_municipal_duplicado(tmp_path: Path) -> None:
    """Evitar que un organismo aparezca más de una vez en el mismo período."""
    archivo = tmp_path / "dai.xlsx"
    pd.DataFrame([_fila_dai(), _fila_dai()]).to_excel(
        archivo, sheet_name="TABLA RESUMEN", index=False
    )

    with pytest.raises(ValueError, match="duplicado"):
        convertir_dai(archivo, 2024, "https://example.org/dai")


@pytest.mark.parametrize(
    "valor,esperado",
    [(100, 0), (90, 10), (110, 10), (0, 100), (-1, None), (None, None)],
)
def test_desviacion_presupuestaria_conserva_sobrejecucion(
    valor: float | None, esperado: float | None
) -> None:
    """Medir distancia al presupuesto sin premiar ni recortar valores superiores a cien."""
    fila = fila_homologada()
    fila.update(
        {
            "ID Clasificación": EJECUCION,
            "Nombre base": "Gasto ejecutado",
            "Descripción base": "Porcentaje de ejecución",
            "Valor": "NaN" if valor is None else str(valor),
            "Periodo": "2024",
        }
    )
    original = dict(fila)

    nueva = indicadores_gestion([fila], cargar_clasificaciones())[0]

    assert nueva["ID Clasificación"] == DESVIACION
    assert nueva["Sentido"] == "negativo"
    assert nueva["Nombre base"] == nueva["Descripción base"] == "NaN"
    assert nueva["Valor"] == ("NaN" if esperado is None else str(float(esperado)))

    assert fila == original
