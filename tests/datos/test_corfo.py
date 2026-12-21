"""Verificar conteos comunales, reservas y denominadores de innovación."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from recoleccion_datos.fuentes.corfo import convertir_adjudicaciones
from recoleccion_datos.infraestructura.configuracion import recolectores
from recoleccion_datos.preparacion.innovacion import tasas_corfo


def _informe_corfo(archivo: Path, datos: list[dict[str, object]]) -> None:
    """Escribir series comunales junto a una serie regional que debe ignorarse."""
    grafico = {
        "x": {
            "hc_opts": {
                "series": [
                    {
                        "name": "region_provincia_y_comuna_beneficiario_a_comuna",
                        "data": datos,
                    },
                    {"name": "region", "data": [{"value": 9999}]},
                ]
            }
        }
    }

    archivo.write_text(
        '<title>Consolidado - 2023</title><script type="application/json">'
        + json.dumps(grafico)
        + "</script>",
        encoding="utf-8",
    )


def test_corfo_usa_comunas_y_ceros_publicados_sin_extrapolar(tmp_path: Path) -> None:
    """Conservar códigos y ceros explícitos, excluyendo totales regionales."""
    archivo = tmp_path / "corfo.html"
    _informe_corfo(
        archivo,
        [
            {
                "codigo_comuna": "01101",
                "region_provincia_y_comuna_beneficiario_a_comuna": "Iquique",
                "value": 5,
            },
            {
                "codigo_comuna": "01107",
                "region_provincia_y_comuna_beneficiario_a_comuna": "Alto Hospicio",
                "value": 0,
            },
        ],
    )

    resultado = convertir_adjudicaciones(archivo, "https://corfo.cl", 2023)

    assert [(f.codigo, f.valor) for f in resultado] == [("01101", 5), ("01107", 0)]
    with pytest.raises(ValueError, match="año"):
        convertir_adjudicaciones(archivo, "https://corfo.cl", 2024)

    assert recolectores(2024)["corfo"].keywords["url"] == ""


def test_corfo_rechaza_conflictos_comunales(tmp_path: Path) -> None:
    """Impedir que una segunda cifra sustituya silenciosamente a la publicada."""
    archivo = tmp_path / "corfo.html"
    _informe_corfo(
        archivo,
        [
            {"codigo_comuna": "01101", "value": 5},
            {"codigo_comuna": "01101", "value": 7},
        ],
    )

    with pytest.raises(ValueError, match="contradictorios"):
        convertir_adjudicaciones(archivo, "https://corfo.cl", 2023)


@pytest.mark.parametrize(
    "valores,esperado",
    [
        (["100"], "50.0"),
        (["0"], "NaN"),
        (["NaN"], "NaN"),
        (["100", "100"], "NaN"),
        ([], "NaN"),
    ],
)
def test_tasas_corfo_exigen_denominador_unico_del_mismo_año(
    valores: list[str], esperado: str
) -> None:
    """Respetar ausencias y rechazar denominadores repetidos o de otro período."""
    corfo = {
        "ID Clasificación": "corfo:corfo_proyectos_adjudicados",
        "CUT homologado": "01101",
        "Periodo": "2023",
        "Valor": "5",
        "URL Fuente": "https://corfo.cl",
    }
    empresas = {
        "ID Clasificación": "sii/empresas:sii_numero_de_empresas",
        "CUT homologado": "01101",
        "Periodo": "2023",
    }
    filas = [
        corfo,
        *[dict(empresas, Valor=v) for v in valores],
        dict(empresas, Periodo="2024", Valor="50"),
    ]

    resultado = tasas_corfo(filas, {})

    assert resultado[0]["Valor"] == esperado
    assert resultado[0]["Periodo"] == "2023"
    assert len(filas) == len(valores) + 2
