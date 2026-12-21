"""Comprobar la identificación territorial de observaciones para agrupaciones regionales."""

from pathlib import Path

import pytest

from recoleccion_datos.preparacion.territorios import CatalogoComunas


@pytest.mark.parametrize(
    ("conjunto", "nombre", "codigo", "nivel", "esperado"),
    [
        ("demo", "  IQUIQUE ", "NaN", "comuna", ("01101", "Iquique", "01", "Tarapacá")),
        (
            "sii/empresas",
            "San Pedro de la Paz",
            "NaN",
            "comuna",
            ("08108", "San Pedro de la Paz", "08", "Biobío"),
        ),
        (
            "retc/emisiones",
            "Chillán",
            "08401",
            "comuna",
            ("16101", "Chillán", "16", "Ñuble"),
        ),
        (
            "retc/emisiones",
            "Chillán",
            "16101",
            "comuna",
            ("16101", "Chillán", "16", "Ñuble"),
        ),
        (
            "cplt",
            "La Calera",
            "NaN",
            "municipalidad",
            ("05502", "Calera", "05", "Valparaíso"),
        ),
        ("otra", "Chillán", "08401", "comuna", None),
        ("retc/emisiones", "Chillán Viejo", "08401", "comuna", None),
        ("demo", "Iquique", "15101", "comuna", None),
        ("demo", "Iquique", "NaN", "provincia", None),
        ("cplt", "Cabo de Hornos y Antártica", "NaN", "municipalidad", None),
        (
            "sii/empresas",
            "Titil",
            "NaN",
            "comuna",
            ("13303", "Tiltil", "13", "Metropolitana de Santiago"),
        ),
        (
            "sii/inscripciones",
            "Titil",
            "NaN",
            "comuna",
            ("13303", "Tiltil", "13", "Metropolitana de Santiago"),
        ),
        (
            "corfo",
            "Paiguano",
            "04105",
            "comuna",
            ("04105", "Paihuano", "04", "Coquimbo"),
        ),
        (
            "corfo",
            "Coihaique",
            "11101",
            "comuna",
            ("11101", "Coyhaique", "11", "Aysén del General Carlos Ibáñez del Campo"),
        ),
        (
            "corfo",
            "Aisén",
            "11201",
            "comuna",
            ("11201", "Aysén", "11", "Aysén del General Carlos Ibáñez del Campo"),
        ),
        ("corfo", "Treguaco", "16207", "comuna", ("16207", "Trehuaco", "16", "Ñuble")),
        ("otra", "Titil", "NaN", "comuna", None),
        (
            "sii/inscripciones",
            "Limarí",
            "NaN",
            "comuna",
            ("04305", "Río Hurtado", "04", "Coquimbo"),
        ),
        ("sii/empresas", "Limarí", "NaN", "comuna", None),
        ("corfo", "Paiguano", "11101", "comuna", None),
    ],
)
def test_catalogo_resuelve_solo_correspondencias_verificadas(
    conjunto: str,
    nombre: str,
    codigo: str,
    nivel: str,
    esperado: tuple[str, str, str, str] | None,
) -> None:
    """Conservar los casos pendientes y distinguir los códigos históricos por fuente."""
    catalogo = CatalogoComunas(
        Path(__file__).resolve().parents[2] / "recoleccion_datos/datos_icc"
    )

    fila = catalogo.homologar(conjunto, nombre, codigo, nivel)
    resultado = tuple(
        fila[campo]
        for campo in ("CUT homologado", "Comuna homologada", "Código región", "Región")
    )

    assert resultado == (esperado or ("NaN",) * 4)
    assert catalogo.resumen()["filas_pendientes"] == int(esperado is None)
