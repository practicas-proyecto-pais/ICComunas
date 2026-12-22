"""Verificar conteos SII, reservas y ceros determinados por el cierre de los rubros."""

from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from recoleccion_datos.fuentes.sii import _innovacion, _rubros_empresas
from recoleccion_datos.infraestructura.observaciones import Observacion
from recoleccion_datos.preparacion.clasificacion import cargar_clasificaciones
from recoleccion_datos.preparacion.indicadores_sii import indicadores_sii
from tests.datos.conftest import fila_homologada


def _archivo(destino: Path, totales: list[str], rubros: list[tuple[str, str]]) -> Path:
    """Construir tablas con reservas en ventas y conteos por rubro del mismo año."""
    total = pd.DataFrame(
        [[2024, "Iquique", v, "*"] for v in totales] + [[2023, "Iquique", "999", "*"]],
        columns=[
            "Año Comercial",
            "Comuna del domicilio o casa matriz",
            "Número de empresas",
            "Ventas anuales en UF",
        ],
    )
    detalle = pd.DataFrame(
        [[2024, "Iquique", r, v, "*"] for r, v in rubros]
        + [[2023, "Iquique", "J - Información y comunicaciones", "999", "*"]],
        columns=[
            "Año Comercial",
            "Comuna del domicilio o casa matriz",
            "Rubro económico",
            "Número de empresas",
            "Ventas anuales en UF",
        ],
    )

    with ZipFile(destino, "w") as z:
        z.writestr("PUB_COMU.txt", total.to_csv(sep="\t", index=False))
        z.writestr("PUB_COMURUBR.txt", detalle.to_csv(sep="\t", index=False))

    return destino


@pytest.mark.parametrize(
    "totales,rubros,cierra",
    [
        (["0"], [], True),
        (["10"], [("A - Agricultura", "7"), ("Sin información", "3")], True),
        (["11"], [("A - Agricultura", "7"), ("Sin información", "3")], False),
        (["9"], [("A - Agricultura", "7"), ("Sin información", "3")], False),
        (["10"], [("A - Agricultura", "*")], False),
        (["*"], [("A - Agricultura", "10")], False),
        ([], [("A - Agricultura", "10")], False),
        (["10", "10"], [("A - Agricultura", "10")], False),
        (["10"], [("A - Agricultura", "5"), ("A - Agricultura", "5")], False),
        (["10"], [("A - Agricultura", "-1"), ("B - Minería", "11")], False),
        (["10"], [("A - Agricultura", "2.5"), ("B - Minería", "7.5")], False),
        (["10.5"], [("A - Agricultura", "10")], False),
        (["10"], [], False),
    ],
)
def test_ceros_exigen_cierre_sin_reservas_ni_duplicados(
    tmp_path: Path,
    totales: list[str],
    rubros: list[tuple[str, str]],
    cierra: bool,
) -> None:
    """Exigir el cierre total, incluido Sin información, antes de deducir I, J y M."""
    archivo = _archivo(tmp_path / "empresas.zip", totales, rubros)

    filas = list(_rubros_empresas(archivo, "https://sii.cl/empresas.zip", 2024))

    assert len(filas) == 3
    assert all(f.año == 2024 and f.periodo == "2024" for f in filas)

    assert all(f.valor == (0 if cierra else None) for f in filas)
    assert all(
        f.estado == ("cero_por_cierre" if cierra else "sin_cierre") for f in filas
    )

    assert all(f.notas for f in filas)
    if cierra:
        assert all(f"Sin información: {totales[0]}" in (f.notas or "") for f in filas)


def test_conteo_publicado_o_reservado_se_conserva(tmp_path: Path) -> None:
    """Conservar el cero explícito y la reserva aunque otros rubros no cierren."""
    archivo = _archivo(
        tmp_path / "empresas.zip",
        ["10"],
        [
            ("J - Información y comunicaciones", "0"),
            ("M - Actividades profesionales, científicas y técnicas", "*"),
        ],
    )

    filas = {
        f.identificador: f for f in _rubros_empresas(archivo, "https://sii.cl", 2024)
    }

    assert (
        filas["sii_empresas_rubro_j"].nombre_base == "J - Información y comunicaciones"
    )
    assert filas["sii_empresas_rubro_j"].valor == 0
    assert filas["sii_empresas_rubro_j"].estado == "preliminar"

    assert filas["sii_empresas_rubro_m"].valor is None
    assert filas["sii_empresas_rubro_m"].estado == "reservado_o_sin_dato"

    assert filas["sii_empresas_alojamiento_comidas"].nombre_base is None
    assert filas["sii_empresas_alojamiento_comidas"].valor is None
    assert filas["sii_empresas_alojamiento_comidas"].estado == "sin_cierre"


def _fila(identificador: str, valor: str, unidad: str) -> dict[str, str]:
    """Preparar un insumo homologado para los dos derivados empresariales."""
    fila = fila_homologada()
    fila.update(
        {
            "ID Clasificación": identificador,
            "Valor": valor,
            "Unidad": unidad,
            "CUT homologado": "01101",
            "Periodo": "2024",
            "Año": "2024",
            "Estado": "publicado",
            "URL Fuente": "https://sii.cl",
        }
    )
    return fila


def _insumo(observacion: Observacion) -> dict[str, str]:
    """Conservar estado y nota del cero al enlazarlo por indicador y CUT."""
    fila = _fila(
        f"sii/empresas:{observacion.identificador}", str(observacion.valor), "empresas"
    )
    fila.update({"Estado": observacion.estado, "Notas": observacion.notas or ""})
    return fila


def test_derivados_conservan_origen_del_cero_verificado(tmp_path: Path) -> None:
    """Recalcular ambas tasas y trasladar el respaldo del cero a sus notas."""
    archivo = _archivo(tmp_path / "empresas.zip", ["10"], [("A - Agricultura", "10")])

    filas = [_insumo(o) for o in _rubros_empresas(archivo, "https://sii.cl", 2024)]
    filas += [
        _fila("sii/empresas:sii_numero_de_empresas", "10", "empresas"),
        _fila("observatorio_publico:poblacion_estimada", "100", "personas"),
    ]

    calculadas = indicadores_sii(filas, cargar_clasificaciones())

    for identificador in (
        "sii_empresas_servicios_conocimiento_pct",
        "sii_empresas_alojamiento_comidas_por_1000_hab",
    ):
        fila = next(f for f in calculadas if f["ID Indicador"] == identificador)

        assert float(fila["Valor"]) == 0
        assert "Cero deducido por cierre del total comunal" in fila["Notas"]


def test_sii_respeta_codigos_año_reservas_y_ausencias(
    tmp_path: Path, tabla_sii: Callable[[list[str], list[list[str]]], str]
) -> None:
    """Evitar sumar otros giros, imputar reservas o crear ceros sin observaciones."""
    archivo = tmp_path / "empresas.zip"
    with ZipFile(archivo, "w") as comprimido:
        comprimido.writestr(
            "PUB_COMU.txt",
            tabla_sii(
                [
                    "Año Comercial",
                    "Comuna del domicilio o casa matriz",
                    "Número de empresas",
                ],
                [
                    ["2024", "Iquique", "100"],
                    ["2024", "Arica", "50"],
                    ["2024", "Calama", "60"],
                    ["2024", "Temuco", "0"],
                    ["2024", "Valdivia", "100"],
                ],
            ),
        )
        comprimido.writestr(
            "PUB_COMUACT.txt",
            tabla_sii(
                [
                    "Año Comercial",
                    "Comuna del domicilio o casa matriz",
                    "Actividad económica",
                    "Número de empresas",
                ],
                [
                    ["2024", "Iquique", "620100 - Programación", "10"],
                    ["2024", "Iquique", "721000 - I+D", "5"],
                    ["2024", "Iquique", "471100 - Comercio", "80"],
                    ["2023", "Iquique", "620100 - Programación", "900"],
                    ["2024", "Arica", "620100 - Programación", "*"],
                    ["2024", "Arica", "721000 - I+D", "2"],
                    ["2024", "Calama", "471100 - Comercio", "60"],
                    ["2024", "Temuco", "620100 - Programación", "0"],
                    ["2024", "Valdivia", "620100 - Programación", "0"],
                ],
            ),
        )

    datos = {
        f.territorio: f.valor for f in _innovacion(archivo, "https://sii.cl", 2024)
    }

    assert datos == {"Iquique": 15.0, "Arica": None, "Temuco": None, "Valdivia": 0.0}


def test_rubros_j_m_conservan_omisiones_reservas_y_año(tmp_path: Path) -> None:
    """Leer rubros completos sin completar comunas ni mezclar años comerciales."""
    archivo = tmp_path / "empresas.zip"
    filas = [
        [2024, "Iquique", "J - Información y comunicaciones", "2"],
        [2024, "Iquique", "M - Actividades profesionales, científicas y técnicas", "3"],
        [2023, "Iquique", "J - Información y comunicaciones", "99"],
        [2024, "Arica", "M - Actividades profesionales, científicas y técnicas", "*"],
    ]
    tabla = pd.DataFrame(
        filas,
        columns=[
            "Año Comercial",
            "Comuna del domicilio o casa matriz",
            "Rubro económico",
            "Número de empresas",
        ],
    )

    with ZipFile(archivo, "w") as z:
        z.writestr("PUB_COMURUBR.txt", tabla.to_csv(sep="\t", index=False))
        z.writestr(
            "PUB_COMU.txt",
            "Año Comercial\tComuna del domicilio o casa matriz\tNúmero de empresas\n",
        )

    datos = list(_rubros_empresas(archivo, "https://www.sii.cl/empresas.zip", 2024))
    publicadas = [f for f in datos if f.estado != "sin_cierre"]

    assert len(publicadas) == 3
    assert [
        (f.identificador, f.valor) for f in publicadas if f.territorio == "Iquique"
    ] == [
        ("sii_empresas_rubro_j", 2),
        ("sii_empresas_rubro_m", 3),
    ]

    assert all(f.valor is None for f in datos if f.territorio == "Arica")
    assert all(f.valor is None for f in datos if f.estado == "sin_cierre")
