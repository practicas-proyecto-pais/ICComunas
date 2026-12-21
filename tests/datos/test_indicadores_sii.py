"""Comprobar cocientes SII con universos compatibles y sin imputar insumos faltantes."""

from __future__ import annotations

from copy import deepcopy

import pytest

from recoleccion_datos.preparacion.clasificacion import (
    Clasificaciones,
    cargar_clasificaciones,
)
from recoleccion_datos.preparacion.indicadores_sii import (
    ALOJAMIENTO_COMIDAS,
    EMPRESAS,
    INSCRIPCIONES,
    POBLACION_ESTIMADA,
    RENTA,
    RUBRO_J,
    RUBRO_M,
    SERVICIOS_CONOCIMIENTO,
    TASA_ALOJAMIENTO_COMIDAS,
    TRABAJADORES,
    indicadores_sii,
)
from recoleccion_datos.preparacion.matrices import construir_matriz_icc
from tests.datos.conftest import fila_homologada


def _insumo(clave: str, valor: str, unidad: str) -> dict[str, str]:
    """Preparar una observación comunal del año comercial 2024."""
    fila = fila_homologada()
    fila.update(
        {
            "ID Clasificación": clave,
            "ID Indicador": clave.split(":")[1],
            "CUT homologado": "01101",
            "Comuna homologada": "Iquique",
            "Unidad Territorial": "Iquique",
            "Periodo": "2024",
            "Año": "2024",
            "Valor": valor,
            "Unidad": unidad,
            "Estado": "observado",
            "Fuente": "SII",
            "URL Fuente": "https://example.org/sii",
        }
    )
    return fila


def test_cocientes_tienen_la_escala_anual_y_por_cien() -> None:
    """Distinguir una renta anual de una mensual y un cociente de un conteo."""
    filas = [
        _insumo(RENTA, "1200", "UF"),
        _insumo(TRABAJADORES, "2", "personas"),
        _insumo(INSCRIPCIONES, "3", "contribuyentes"),
        _insumo(EMPRESAS, "40", "empresas"),
        _insumo(ALOJAMIENTO_COMIDAS, "3", "empresas"),
        _insumo(POBLACION_ESTIMADA, "600", "personas"),
    ]

    resultado = indicadores_sii(filas, {})
    valores = {fila["ID Indicador"]: float(fila["Valor"]) for fila in resultado}

    assert valores == {
        "sii_renta_anual_por_trabajador_ponderado": 600,
        "sii_primeras_inscripciones_por_100_empresas": 7.5,
        "sii_empresas_alojamiento_comidas_por_1000_hab": 5,
    }
    assert all(
        fila["Sentido"] == "neutro" and fila["Categoría"] == "NaN" for fila in resultado
    )
    assert all(
        "Numerador:" in fila["Notas"] and "Denominador:" in fila["Notas"]
        for fila in resultado
    )
    assert filas[0]["Valor"] == "1200" and filas[2]["Valor"] == "3"


@pytest.mark.parametrize(
    "tipo,caso",
    [
        ("renta", "ausente"),
        ("renta", "reservado"),
        ("renta", "duplicado"),
        ("renta", "otro_periodo"),
        ("renta", "otra_comuna"),
        ("renta", "unidad"),
        ("renta", "año_incompatible"),
        ("renta", "numerador_ausente"),
        ("renta", "numerador_duplicado"),
        ("renta", "numerador_reservado"),
        ("renta", "cero"),
        ("inscripciones", "reservado"),
        ("inscripciones", "negativo"),
        ("alojamiento_comidas", "reservado"),
        ("alojamiento_comidas", "infinito"),
    ],
)
def test_insumos_invalidos_producen_faltante(tipo: str, caso: str) -> None:
    """Rechazar reservas y cruces inconsistentes sin convertirlos en cero ni sumar duplicados."""
    if tipo == "renta":
        n, d = _insumo(RENTA, "1200", "UF"), _insumo(TRABAJADORES, "2", "personas")
        identificador = "sii_renta_anual_por_trabajador_ponderado"
    elif tipo == "inscripciones":
        n, d = (
            _insumo(INSCRIPCIONES, "3", "contribuyentes"),
            _insumo(EMPRESAS, "40", "empresas"),
        )
        identificador = "sii_primeras_inscripciones_por_100_empresas"
    else:
        n, d = (
            _insumo(ALOJAMIENTO_COMIDAS, "3", "empresas"),
            _insumo(POBLACION_ESTIMADA, "600", "personas"),
        )
        identificador = TASA_ALOJAMIENTO_COMIDAS.split(":", 1)[1]

    filas = [n, d]
    cambios = {
        "reservado": {"Valor": "*"},
        "cero": {"Valor": "0"},
        "negativo": {"Valor": "-1"},
        "otro_periodo": {"Periodo": "2023", "Año": "2023"},
        "otra_comuna": {"CUT homologado": "01401"},
        "unidad": {"Unidad": "otra"},
        "infinito": {"Valor": "inf"},
        "año_incompatible": {"Año": "2023"},
    }
    if caso in cambios:
        d.update(cambios[caso])
    elif caso == "ausente":
        filas.remove(d)
    elif caso == "numerador_ausente":
        filas.remove(n)
    elif caso == "numerador_reservado":
        n["Estado"] = "reservado_o_sin_dato"
    elif caso == "numerador_duplicado":
        filas.append(dict(n))
    elif caso == "duplicado":
        filas.append(dict(d))

    resultado = [
        fila
        for fila in indicadores_sii(filas, {})
        if fila["ID Indicador"] == identificador
    ]
    assert resultado and all(fila["Valor"] == "NaN" for fila in resultado)


def test_cero_publicado_del_numerador_se_conserva() -> None:
    """Conservar un cero observado cuando su denominador es válido."""
    resultado = indicadores_sii(
        [
            _insumo(INSCRIPCIONES, "0", "contribuyentes"),
            _insumo(EMPRESAS, "40", "empresas"),
        ],
        {},
    )

    assert len(resultado) == 1 and float(resultado[0]["Valor"]) == 0


@pytest.mark.parametrize("valor,esperado", [("0", "0.0"), ("-1", "NaN")])
def test_tasa_alojamiento_conserva_ceros_y_rechaza_conteos_negativos(
    valor: str,
    esperado: str,
) -> None:
    """Distinguir el cero publicado de un conteo empresarial inválido."""
    filas = [
        _insumo(ALOJAMIENTO_COMIDAS, valor, "empresas"),
        _insumo(POBLACION_ESTIMADA, "600", "personas"),
    ]

    resultado = indicadores_sii(filas, {})

    assert len(resultado) == 1
    assert resultado[0]["Valor"] == esperado
    assert "2024" in resultado[0]["Notas"]
    assert POBLACION_ESTIMADA in resultado[0]["Notas"]


def test_procedencia_constante_permite_exportar_ausencias_de_un_insumo() -> None:
    """Conservar el indicador y el faltante aunque una comuna no tenga primera inscripción publicada."""
    n = _insumo(INSCRIPCIONES, "3", "contribuyentes")
    d = _insumo(EMPRESAS, "40", "empresas")
    n["URL Fuente"], d["URL Fuente"] = (
        "https://example.org/altas",
        "https://example.org/empresas",
    )

    otra = dict(d)
    otra.update({"CUT homologado": "01405", "Comuna homologada": "Pica"})

    identificador = "sii/derivados:sii_primeras_inscripciones_por_100_empresas"
    clasificaciones: Clasificaciones = {
        identificador: {"Categoría": "Dinámica Empresarial", "Sentido": "positivo"}
    }

    resultado = indicadores_sii([n, d, otra], clasificaciones)

    assert len({fila["URL Fuente"] for fila in resultado}) == 1

    exportadas, resumen = construir_matriz_icc(resultado)

    assert resumen["variables"] == 1 and len(exportadas) == 2
    assert {fila["Valor"] for fila in exportadas} == {"7.5", "NaN"}


@pytest.mark.parametrize(
    "caso,esperado",
    [
        ("normal", 50),
        ("ceros", 0),
        ("falta_j", None),
        ("reserva_m", None),
        ("duplicado_j", None),
        ("otro_año", None),
        ("denominador_cero", None),
        ("negativo", None),
        ("supera_total", None),
    ],
)
def test_porcentaje_conocimiento_exige_tres_insumos_compatibles(
    caso: str, esperado: float | None
) -> None:
    """Calcular J más M sobre total, conservando faltantes y rechazando cruces inconsistentes."""
    filas = []
    for clave, valor in ((RUBRO_J, "2"), (RUBRO_M, "3"), (EMPRESAS, "10")):
        fila = fila_homologada()
        fila.update(
            {
                "ID Clasificación": clave,
                "CUT homologado": "01101",
                "Periodo": "2024",
                "Año": "2024",
                "Valor": valor,
                "Unidad": "empresas",
                "Estado": "publicado",
                "URL Fuente": "https://sii.cl",
            }
        )
        filas.append(fila)

    if caso == "ceros":
        filas[0]["Valor"] = filas[1]["Valor"] = "0"
    elif caso == "falta_j":
        filas.pop(0)
    elif caso == "reserva_m":
        filas[1]["Valor"] = "*"
    elif caso == "duplicado_j":
        filas.append(dict(filas[0]))
    elif caso == "otro_año":
        filas[0].update({"Periodo": "2023", "Año": "2023"})
    elif caso == "denominador_cero":
        filas[2]["Valor"] = "0"
    elif caso == "negativo":
        filas[0]["Valor"] = "-1"
    elif caso == "supera_total":
        filas[1]["Valor"] = "20"

    originales = deepcopy(filas)

    datos = indicadores_sii(filas, cargar_clasificaciones())

    resultado = next(
        f
        for f in datos
        if f["ID Clasificación"] == SERVICIOS_CONOCIMIENTO and f["Periodo"] == "2024"
    )

    assert resultado["Valor"] == ("NaN" if esperado is None else str(float(esperado)))
    assert resultado["Categoría"] == "Capacidad de Innovación"

    assert filas == originales
