"""Comprobar la exportación comunal completa y su carga directa como fuente externa del ICC."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from recoleccion_datos.preparacion.clasificacion import Clasificaciones
from recoleccion_datos.preparacion.matrices import (
    construir_matriz_icc,
    guardar_matrices,
)
from recoleccion_datos.preparacion.perfil_comunal import construir_perfil
from src import ICC, HiperparametrosICC
from tests.datos.conftest import fila_homologada


@pytest.fixture
def observaciones() -> list[dict[str, str]]:
    """Representar dos indicadores homónimos, con notas y años propios de cada comuna."""
    filas = []
    for nombre, codigo, region, año, positivo, negativo in (
        ("Iquique", "01101", "Tarapacá", "2024", "10", "4"),
        ("Pozo Almonte", "01401", "Tarapacá", "2025", "30", "2"),
        ("Pica", "01405", "Tarapacá", "2024", "NaN", "NaN"),
    ):
        for fuente, sentido, valor in (
            ("fuente_a", "positivo", positivo),
            ("fuente_b", "negativo", negativo),
        ):
            fila = fila_homologada()
            fila.update(
                {
                    "Unidad Territorial": nombre.upper(),
                    "Comuna homologada": nombre,
                    "Código CUT": codigo,
                    "CUT homologado": codigo,
                    "Código región": "01",
                    "Región": region,
                    "Nivel Territorial": "comuna",
                    "Variable": "Puntaje publicado",
                    "ID Clasificación": f"{fuente}:puntaje",
                    "Subsistema": "Resiliencia territorial",
                    "Categoría": "Exposición a Riesgos",
                    "Sentido": sentido,
                    "Valor": valor,
                    "Periodo": "2024-2025",
                    "Año": año,
                    "Fuente": fuente,
                    "URL Fuente": f"https://example.org/{fuente}/datos",
                    "URL Institución": f"https://example.org/{fuente}",
                    "Notas": f"Informe de {nombre} en {año}",
                    "Límite inferior": positivo,
                }
            )
            filas.append(fila)

    return filas


def test_matrices_separan_la_revision_de_los_datos_exportados(
    observaciones: list[dict[str, str]], tmp_path: Path
) -> None:
    """Excluir las anotaciones internas sin descartar observaciones ni cambiar las entradas."""
    internas = {
        "Comentarios de clasificación": "Decisión de prueba",
        "Grupo de revisión": "Grupo de prueba",
    }
    observaciones[0].update(internas)
    observaciones[2].update(dict.fromkeys(internas, "Otro criterio"))
    originales = [fila.copy() for fila in observaciones]

    filas, _ = construir_matriz_icc(observaciones)
    assert len(filas) == len(observaciones)
    assert all(internas.keys().isdisjoint(fila) for fila in filas)
    guardar_matrices(tmp_path, observaciones, filas)

    for nombre in ("matriz_completa.csv", "matriz_icc.csv"):
        archivo = tmp_path / nombre
        with archivo.open(encoding="utf-8", newline="") as entrada:
            lector = csv.DictReader(entrada)
            assert internas.keys().isdisjoint(lector.fieldnames or [])
            assert len(list(lector)) == len(observaciones)

        contenido = archivo.read_text(encoding="utf-8")
        assert all(texto not in contenido for texto in internas.values())

    assert observaciones == originales


def test_matriz_icc_se_carga_y_calcula_sin_transformaciones(
    observaciones: list[dict[str, str]],
    tmp_path: Path,
    directorio_datos_2016: Path,
) -> None:
    """Calcular valores conocidos conservando NaN y la fuente original de cada indicador."""
    observaciones[0]["Nombre base"] = "Puntaje A"
    observaciones[0]["Descripción base"] = "Texto uno"
    observaciones[2]["Descripción base"] = "Texto dos"
    original = [fila.copy() for fila in observaciones]

    filas, resumen = construir_matriz_icc(observaciones)

    guardar_matrices(tmp_path, observaciones, filas)

    perfil, _ = construir_perfil(observaciones, {}, 2024)
    perfil_json = tmp_path / "datos_comunas.json"
    perfil_json.write_text(json.dumps(perfil), encoding="utf-8")

    icc = ICC(
        datos_externos=tmp_path / "matriz_icc.csv",
        datos_encuesta=directorio_datos_2016 / "encuesta_icc_original.csv",
        preguntas_indices=directorio_datos_2016 / "preguntas_indices.json",
        datos_comunas=perfil_json,
    )

    resultado = icc.calcular(
        HiperparametrosICC(
            matriz={
                "incluir_externos": True,
                "incluir_encuesta": False,
                "invalidos": "error",
            }
        )
    )

    assert resultado["Iquique"] == pytest.approx(0)
    assert resultado["Pozo Almonte"] == pytest.approx(100)
    assert pd.isna(resultado["Pica"])

    assert set(icc.matriz.atributos["fuente_original"]) == {"fuente_a", "fuente_b"}
    assert icc.matriz.atributos["nombre base"].dropna().tolist() == ["Puntaje A"]
    assert icc.matriz.atributos["descripción base"].isna().all()
    assert set(icc.matriz.atributos["periodo"]) == {"2024-2025"}
    assert "grupo de revisión" not in icc.matriz.atributos
    assert "comentarios de clasificación" not in icc.matriz.atributos

    assert set(icc.matriz.atributos.index.get_level_values("Variable")) == {
        "Puntaje publicado (fuente_a)",
        "Puntaje publicado (fuente_b)",
    }
    assert set(icc.matriz.atributos["id clasificación"]) == {
        "fuente_a:puntaje",
        "fuente_b:puntaje",
    }

    assert resumen["observaciones"] == 6
    assert resumen["variables"] == 2
    assert resumen["comunas"] == 3
    assert resumen["exclusiones"] == []

    assert observaciones == original
    with (tmp_path / "matriz_completa.csv").open(
        encoding="utf-8", newline=""
    ) as archivo:
        assert list(csv.DictReader(archivo)) == original


@pytest.mark.parametrize(
    ("cambio", "motivo"),
    [
        ({"Sentido": "neutro"}, "sin_sentido_positivo_o_negativo"),
        ({"Subsistema": "NaN"}, "sin_subsistema"),
        ({"Categoría": "NaN"}, "sin_categoria"),
        ({"CUT homologado": "NaN"}, "sin_comuna_homologada"),
    ],
)
def test_pendientes_permanecen_en_completa_y_se_documentan(
    observaciones: list[dict[str, str]], cambio: dict[str, str], motivo: str
) -> None:
    """Registrar el motivo de cada exclusión sin modificar la observación publicada."""
    observaciones[0].update(cambio)

    filas, resumen = construir_matriz_icc(observaciones)

    assert len(filas) == 5
    assert observaciones[0].items() >= cambio.items()
    assert resumen["exclusiones"] == [
        {"variable": "fuente_a:puntaje", "motivos": [motivo], "observaciones": 1}
    ]


def test_no_fiable_conserva_valor_estado_e_intervalos_en_completa(
    observaciones: list[dict[str, str]], tmp_path: Path
) -> None:
    """Excluir únicamente la estimación incierta sin alterar el registro publicado."""
    observaciones[0]["Estado"] = "no_fiable"
    originales = [fila.copy() for fila in observaciones]

    seleccionadas, resumen = construir_matriz_icc(observaciones)

    guardar_matrices(tmp_path, observaciones, seleccionadas)

    with (tmp_path / "matriz_completa.csv").open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == originales

    assert observaciones == originales
    assert not any(
        f["Unidad Territorial"] == "Iquique"
        and f["ID Clasificación"] == "fuente_a:puntaje"
        for f in seleccionadas
    )
    assert any(
        f["Unidad Territorial"] == "Iquique"
        and f["ID Clasificación"] == "fuente_b:puntaje"
        for f in seleccionadas
    )
    assert resumen["exclusiones"] == [
        {
            "variable": "fuente_a:puntaje",
            "motivos": ["estimacion_no_fiable"],
            "observaciones": 1,
        }
    ]


@pytest.mark.parametrize(
    "estado", ["estimado", "calculado", "observado", "cero_por_cierre"]
)
def test_estimaciones_y_ceros_validos_siguen_en_icc(
    observaciones: list[dict[str, str]], estado: str
) -> None:
    """Distinguir la marca no_fiable de las estimaciones oficiales y derivados válidos."""
    observaciones[0]["Estado"] = estado

    seleccionadas, resumen = construir_matriz_icc(observaciones)

    assert len(seleccionadas) == len(observaciones)
    assert resumen["exclusiones"] == []


def test_periodos_superpuestos_no_se_agregan_ni_se_eligen(
    observaciones: list[dict[str, str]],
) -> None:
    """Excluir ambos valores de una comuna e indicador cuando más de un período lo representa."""
    observaciones.append({**observaciones[0], "Periodo": "2024"})

    filas, resumen = construir_matriz_icc(observaciones)

    assert len(filas) == 5
    assert not any(
        fila["Unidad Territorial"] == "Iquique"
        and fila["ID Clasificación"] == "fuente_a:puntaje"
        for fila in filas
    )
    assert resumen["exclusiones"] == [
        {
            "variable": "fuente_a:puntaje",
            "motivos": ["observaciones_repetidas"],
            "observaciones": 2,
        }
    ]


def test_metadatos_contradictorios_excluyen_el_indicador(
    observaciones: list[dict[str, str]],
) -> None:
    """Impedir la carga de indicadores cuya categoría o período cambia entre comunas."""
    observaciones[0]["Periodo"] = "2024"

    filas, resumen = construir_matriz_icc(observaciones)

    assert {fila["ID Clasificación"] for fila in filas} == {"fuente_b:puntaje"}
    assert resumen["exclusiones"] == [
        {
            "variable": "fuente_a:puntaje",
            "motivos": ["metadatos_inconsistentes"],
            "observaciones": 3,
        }
    ]


def test_nombre_icc_tiene_prioridad_sin_perder_nombre_publicado(
    observaciones: list[dict[str, str]],
) -> None:
    """Usar la etiqueta manual y conservar los nombres únicos publicados sin sufijos."""
    for fila in observaciones:
        if fila["ID Clasificación"] == "fuente_a:puntaje":
            fila["Nombre ICC"] = "Capacidad de respuesta"

    filas, _ = construir_matriz_icc(observaciones)

    assert {fila["Variable"] for fila in filas} == {
        "Capacidad de respuesta",
        "Puntaje publicado",
    }
    assert {fila["Nombre publicado"] for fila in filas} == {"Puntaje publicado"}


def test_homonimos_se_distinguen_por_unidad(
    observaciones: list[dict[str, str]],
) -> None:
    """Distinguir una cantidad de viviendas de su porcentaje sin usar identificadores técnicos."""
    for fila in observaciones:
        fila["Variable"] = "Viviendas irrecuperables"
        fila["Unidad"] = "viviendas" if fila["Fuente"] == "fuente_a" else "%"

    filas, _ = construir_matriz_icc(observaciones)

    assert {fila["Variable"] for fila in filas} == {
        "Viviendas irrecuperables (viviendas)",
        "Viviendas irrecuperables (%)",
    }


def test_nombres_aun_ambiguos_requieren_decision_manual(
    observaciones: list[dict[str, str]],
) -> None:
    """Pedir una etiqueta manual si el nombre, la unidad y la fuente coinciden."""
    for fila in observaciones:
        fila["Fuente"] = "Misma fuente"

    with pytest.raises(ValueError, match="Defina nombres distintos en Nombre"):
        construir_matriz_icc(observaciones)


def test_matriz_exporta_textos_del_registro_y_conserva_el_nombre_de_origen(
    observaciones: list[dict[str, str]],
) -> None:
    """Usar la revisión conceptual del registro sin alterar la tabla completa."""
    clasificaciones: Clasificaciones = {
        f"{fuente}:puntaje": {
            "Nombre": f"Nombre revisado {fuente}",
            "Descripción": f"Definición revisada {fuente}",
        }
        for fuente in ("fuente_a", "fuente_b")
    }
    for fila in observaciones:
        fila["Descripción"] = "Definición de origen"
        fila["Nombre ICC"] = "Alias anterior"

    observaciones[0]["Nombre base"] = "Título del catálogo"
    observaciones[0]["Descripción base"] = "Definición literal"
    original = [dict(fila) for fila in observaciones]

    filas, _ = construir_matriz_icc(observaciones, clasificaciones=clasificaciones)

    assert len(filas) == len(observaciones)
    for fila in filas:
        if fila["ID Clasificación"] == "fuente_a:puntaje":
            assert fila["Nombre base"] == "Título del catálogo"
            assert fila["Descripción base"] == "Definición literal"
        else:
            assert fila["Nombre base"] == fila["Descripción base"] == "NaN"

    for fila in filas:
        ficha = clasificaciones[fila["ID Clasificación"]]
        assert fila["Variable"] == ficha["Nombre"]
        assert fila["Descripción"] == ficha["Descripción"]
        assert fila["Nombre publicado"] == "Puntaje publicado"

    assert observaciones == original


def test_perfil_identifica_el_nombre_y_descripcion_revisados(
    observaciones: list[dict[str, str]],
) -> None:
    """Guardar el nombre como clave numérica y la descripción en su procedencia."""
    nombre, descripcion = "Atributo revisado", "Definición revisada del atributo"

    perfil, procedencia = construir_perfil(
        observaciones,
        {"fuente_a:puntaje": {"Nombre": nombre, "Descripción": descripcion}},
        2024,
    )

    assert perfil["Iquique"][nombre] == 10

    fuentes = procedencia["comunas"]
    assert isinstance(fuentes, dict)
    assert fuentes["Iquique"][nombre][0]["Nombre"] == nombre
    assert fuentes["Iquique"][nombre][0]["Descripción"] == descripcion
