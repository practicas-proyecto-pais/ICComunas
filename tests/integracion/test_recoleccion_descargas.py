"""Probar las descargas anuales y la integración completa del estudio de 2024."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from recoleccion_datos import recoleccion
from recoleccion_datos.preparacion.periodos import periodo_admitido
from src import ICC

pytestmark = pytest.mark.integracion


def _recolectar(
    año: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Any]]:
    """Descargar en una carpeta temporal y verificar los archivos y errores de fuente."""
    registro = tmp_path / "clasificacion_variables.json"
    registro.write_bytes(recoleccion.ARCHIVO_CLASIFICACION.read_bytes())
    monkeypatch.setattr(recoleccion, "ARCHIVO_CLASIFICACION", registro)
    monkeypatch.setattr(recoleccion, "RAIZ", tmp_path)

    matriz = recoleccion.recolectar_datos(año)
    directorio = matriz.parent

    assert matriz == tmp_path / "data" / "extracciones" / str(año) / "matriz_icc.csv"
    assert not (directorio.parent / f"recoleccion_{año}_temp").exists()
    archivos = set(directorio.iterdir())
    assert {p.name for p in archivos} == {
        "configuracion.json",
        "matriz_completa.csv",
        "matriz_icc.csv",
        "datos_comunas.json",
        "datos_comunas.procedencia.json",
    }
    assert all(p.is_file() for p in archivos)

    configuracion = json.loads(
        (directorio / "configuracion.json").read_text(encoding="utf-8")
    )
    assert configuracion["año"] == año
    errores = {
        nombre: ficha["motivo"]
        for nombre, ficha in configuracion["fuentes"].items()
        if ficha["estado"] == "error"
    }
    assert not errores, f"Errores de recolección en {año}: {errores}"

    return matriz, configuracion


def _verificar_salidas(matriz: Path, año: int, configuracion: dict[str, Any]) -> bool:
    """Validar la publicación de referencia e indicar si hay datos para cargar en el ICC."""
    directorio = matriz.parent
    perfil = json.loads((directorio / "datos_comunas.json").read_text(encoding="utf-8"))
    procedencia = json.loads(
        (directorio / "datos_comunas.procedencia.json").read_text(encoding="utf-8")
    )

    completa = pd.read_csv(directorio / "matriz_completa.csv", dtype="string")
    entrada_icc = pd.read_csv(matriz, dtype="string")
    fuentes = configuracion["fuentes"]

    assert procedencia["año"] == año
    assert len(completa) == configuracion["observaciones"]
    assert len(entrada_icc) == configuracion["matriz_icc"]["observaciones"]

    esperadas = set(recoleccion.recolectores(año))
    if año == 2024:
        esperadas.add("corfo__2023")

    assert set(fuentes) == esperadas

    for fuente in fuentes.values():
        assert fuente["estado"] in ("disponible", "ausente")
        if fuente["estado"] == "disponible":
            assert fuente["observaciones"] > 0
        else:
            assert fuente["motivo"]

        for descarga in fuente["descargas"]:
            assert len(descarga["sha256"]) == 64
            assert descarga["tamaño_bytes"] > 0
            assert descarga["fecha_descarga_utc"].endswith("+00:00")

    # Las filas finales incluyen también indicadores derivados de las descargas.
    assert completa.empty == all(f["estado"] == "ausente" for f in fuentes.values())
    excepciones = configuracion["clasificacion"]["excepciones_temporales"]
    periodos = completa[["ID Clasificación", "Periodo"]].drop_duplicates()
    for indicador, periodo in periodos.itertuples(index=False, name=None):
        assert periodo_admitido(periodo, año, indicador, excepciones)

    assert completa[["Fuente", "URL Fuente"]].notna().all().all()

    assert set(entrada_icc["ID Clasificación"]) <= set(completa["ID Clasificación"])
    assert set(entrada_icc["Unidad Territorial"]) <= perfil.keys()
    assert entrada_icc["Sentido"].isin(("positivo", "negativo")).all()
    assert entrada_icc[["Subsistema", "Categoría"]].notna().all().all()
    assert not entrada_icc.duplicated(
        ["Unidad Territorial", "Subsistema", "Variable"]
    ).any()

    assert (
        entrada_icc["ID Clasificación"].nunique()
        == configuracion["matriz_icc"]["variables"]
    )
    assert (
        entrada_icc["Unidad Territorial"].nunique()
        == configuracion["matriz_icc"]["comunas"]
    )

    nombres = {
        ficha["Nombre"]
        for ficha in configuracion["clasificacion"]["datos_comunales"].values()
    }
    assert set(procedencia["seleccion"].values()) == nombres
    assert all(set(ficha) == {"Codigo", *nombres} for ficha in perfil.values())

    return not entrada_icc.empty


def _verificar_carga_icc(matriz: Path) -> None:
    """Cargar y normalizar la matriz real sin una fuente de encuesta."""
    icc = ICC(
        datos_externos=matriz,
        datos_comunas=matriz.with_name("datos_comunas.json"),
    )

    datos = icc.matriz.construir_matriz_datos(
        incluir_externos=True, incluir_encuesta=False, invalidos="error"
    )

    normalizada = icc.matriz.normalizar_matriz()

    assert not datos.empty
    assert normalizada.index.equals(datos.index)
    assert (
        (normalizada.isna() | ((normalizada >= 0) & (normalizada <= 100))).all().all()
    )


@pytest.mark.descargas_reales(opcional=True)
@pytest.mark.parametrize("año", [2024])
def test_recoleccion_con_descargas_reales(
    año: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Descargar todas las fuentes y validar las salidas anuales sin reemplazar datos del repositorio."""
    matriz, configuracion = _recolectar(año, tmp_path, monkeypatch)

    if _verificar_salidas(matriz, año, configuracion):
        _verificar_carga_icc(matriz)
    else:
        pytest.skip("La extracción de 2024 no produjo indicadores aptos para el ICC.")


@pytest.mark.descargas_reales(opcional=True)
@pytest.mark.parametrize("año", [2025, 2026])
def test_descarga_anual_con_fuentes_disponibles(
    año: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exigir al menos una fuente disponible sin fijar la cobertura anual."""
    _, configuracion = _recolectar(año, tmp_path, monkeypatch)
    fuentes = configuracion["fuentes"]

    assert any(ficha["estado"] == "disponible" for ficha in fuentes.values()), (
        f"Ninguna fuente disponible para {año}."
    )
