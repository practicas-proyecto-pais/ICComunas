"""Verificar superficie y tasas con insumos comunales compatibles y ausencias explícitas."""

import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import pandas as pd
import pytest

from recoleccion_datos import recoleccion
from recoleccion_datos.infraestructura.configuracion import PREPARADORES_INDICADORES
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
)
from recoleccion_datos.preparacion.clasificacion import (
    anotaciones_csv,
    cargar_clasificaciones,
)
from recoleccion_datos.preparacion.indicadores_territoriales import (
    DENSIDAD,
    INCENDIOS,
    POBLACION,
    SUPERFICIE,
    TASA_INCENDIOS,
    TASA_VIVIENDAS,
    VIVIENDAS,
    VIVIENDAS_APROBADAS,
    indicadores_territoriales,
)
from recoleccion_datos.preparacion.matrices import construir_matriz_icc
from tests.datos.conftest import fila_homologada

# isort: split

DEFICIT_PUBLICADO = "observatorio_publico:minvu_deficit_por_100_hogares"


def _insumo(clave: str, valor: str, unidad: str) -> dict[str, str]:
    """Preparar un insumo censal o de temporada con identificación territorial explícita."""
    fila = fila_homologada()
    fila.update(
        {
            "ID Clasificación": clave,
            "ID Indicador": clave.split(":", 1)[1],
            "CUT homologado": "01101",
            "Comuna homologada": "Iquique",
            "Unidad Territorial": "Iquique",
            "Periodo": "2023-2024" if clave == INCENDIOS else "2024",
            "Año": "2023" if clave == INCENDIOS else "2024",
            "Valor": valor,
            "Unidad": unidad,
            "Estado": "observado",
            "Fuente": "Fuente publicada",
            "URL Fuente": f"https://example.org/{clave.split(':', 1)[1]}",
            "URL Institución": "https://example.org",
        }
    )
    return fila


@pytest.fixture
def insumos() -> list[dict[str, str]]:
    """Definir cocientes verificables y una temporada publicada en otra comuna."""
    otra = _insumo(INCENDIOS, "2", "incendios")
    otra.update({"CUT homologado": "01401", "Comuna homologada": "Huara"})
    return [
        _insumo(POBLACION, "1000", "personas"),
        _insumo(DENSIDAD, "10", "hab/km²"),
        _insumo(INCENDIOS, "20", "incendios"),
        _insumo(VIVIENDAS_APROBADAS, "12", "viviendas"),
        _insumo(VIVIENDAS, "600", "viviendas"),
        otra,
    ]


@pytest.mark.parametrize(
    "periodo,año",
    [("2024", "2024"), ("2023-2025", "2023"), ("2023-2024", "2024")],
)
def test_temporada_de_incendios_exige_rango_y_año_inicial(
    insumos: list[dict[str, str]], periodo: str, año: str
) -> None:
    """Distinguir la temporada del incendio del período anual de su denominador."""
    incendio = next(fila for fila in insumos if fila["ID Clasificación"] == INCENDIOS)
    incendio.update({"Periodo": periodo, "Año": año})
    resultado = indicadores_territoriales(insumos, cargar_clasificaciones())
    fila = next(
        f
        for f in resultado
        if f["ID Clasificación"] == TASA_INCENDIOS and f["CUT homologado"] == "01101"
    )
    assert fila["Valor"] == "NaN"
    assert fila["Estado"] == "insumos_no_validos"


def test_cocientes_y_periodos_conservan_los_insumos(
    insumos: list[dict[str, str]],
) -> None:
    """Comprobar las unidades, fórmulas, registros y períodos de los tres derivados."""
    anteriores = deepcopy(insumos)
    clasificaciones = cargar_clasificaciones()
    clasificaciones[SUPERFICIE].pop("Comentarios de clasificación", None)
    clasificaciones[TASA_INCENDIOS]["Comentarios de clasificación"] = "Decisión interna"

    resultado = indicadores_territoriales(insumos, clasificaciones)
    comunales = {
        f["ID Clasificación"]: f for f in resultado if f["CUT homologado"] == "01101"
    }

    assert insumos == anteriores

    assert float(comunales[SUPERFICIE]["Valor"]) == 100
    assert float(comunales[TASA_INCENDIOS]["Valor"]) == 20

    assert float(comunales[TASA_VIVIENDAS]["Valor"]) == 20
    assert comunales[TASA_VIVIENDAS]["Sentido"] == "positivo"
    assert comunales[TASA_VIVIENDAS]["Categoría"] == "Entorno Urbano"
    assert comunales[TASA_VIVIENDAS]["Periodo"] == "2024"

    assert comunales[SUPERFICIE]["Unidad"] == "km²"

    assert comunales[TASA_INCENDIOS]["Periodo"] == "2023-2024"
    assert comunales[TASA_INCENDIOS]["Año"] == "2023"
    notas = comunales[TASA_INCENDIOS]["Notas"]
    assert "período 2024" in notas
    assert INCENDIOS in notas and SUPERFICIE in notas
    assert "Decisión interna" not in notas


@pytest.mark.parametrize(
    "derivado,numerador,denominador,caso",
    [
        (SUPERFICIE, POBLACION, DENSIDAD, "denominador_ausente"),
        (SUPERFICIE, POBLACION, DENSIDAD, "denominador_duplicado"),
        (SUPERFICIE, POBLACION, DENSIDAD, "denominador_negativo"),
        (SUPERFICIE, POBLACION, DENSIDAD, "denominador_infinito"),
        (SUPERFICIE, POBLACION, DENSIDAD, "unidad"),
        (SUPERFICIE, POBLACION, DENSIDAD, "periodo"),
        (SUPERFICIE, POBLACION, DENSIDAD, "año"),
        (SUPERFICIE, POBLACION, DENSIDAD, "otra_comuna"),
        (SUPERFICIE, POBLACION, DENSIDAD, "sin_cut"),
        (SUPERFICIE, POBLACION, DENSIDAD, "numerador_ausente"),
        (SUPERFICIE, POBLACION, DENSIDAD, "numerador_duplicado"),
        (SUPERFICIE, POBLACION, DENSIDAD, "numerador_negativo"),
        (SUPERFICIE, POBLACION, DENSIDAD, "numerador_no_finito"),
        (SUPERFICIE, POBLACION, DENSIDAD, "numerador_reservado"),
        (TASA_INCENDIOS, INCENDIOS, DENSIDAD, "denominador_cero"),
        (TASA_VIVIENDAS, VIVIENDAS_APROBADAS, VIVIENDAS, "denominador_ausente"),
    ],
)
def test_insumos_invalidos_producen_nan(
    insumos: list[dict[str, str]],
    derivado: str,
    numerador: str,
    denominador: str,
    caso: str,
) -> None:
    """Rechazar cruces ambiguos y denominadores inválidos sin convertir ausencias en ceros."""
    n = next(f for f in insumos if f["ID Clasificación"] == numerador)
    d = next(f for f in insumos if f["ID Clasificación"] == denominador)
    cambios = {
        "denominador_cero": {"Valor": "0"},
        "denominador_negativo": {"Valor": "-1"},
        "denominador_infinito": {"Valor": "inf"},
        "unidad": {"Unidad": "otra"},
        "periodo": {"Periodo": "2025", "Año": "2025"},
        "año": {"Año": "2023"},
        "otra_comuna": {"CUT homologado": "01401"},
        "sin_cut": {"CUT homologado": "NaN"},
    }
    if caso in cambios:
        d.update(cambios[caso])
    elif caso == "denominador_ausente":
        insumos.remove(d)
    elif caso == "denominador_duplicado":
        insumos.append(dict(d))
    elif caso == "numerador_ausente":
        insumos.remove(n)
    elif caso == "numerador_duplicado":
        insumos.append(dict(n))
    elif caso == "numerador_reservado":
        n["Estado"] = "reservado_o_sin_dato"
    elif caso == "numerador_negativo":
        n["Valor"] = "-1"
    elif caso == "numerador_no_finito":
        n["Valor"] = "inf"

    resultado = indicadores_territoriales(insumos, cargar_clasificaciones())

    fila = next(
        f
        for f in resultado
        if f["ID Clasificación"] == derivado and f["CUT homologado"] == "01101"
    )

    assert fila["Valor"] == "NaN"
    assert fila["Estado"] == "insumos_no_validos"


@pytest.mark.parametrize(
    "numerador,derivado",
    [(INCENDIOS, TASA_INCENDIOS), (VIVIENDAS_APROBADAS, TASA_VIVIENDAS)],
)
def test_ceros_publicados_se_conservan(
    insumos: list[dict[str, str]],
    numerador: str,
    derivado: str,
) -> None:
    """Conservar cero en la tasa cuando el numerador publicado es cero."""
    next(f for f in insumos if f["ID Clasificación"] == numerador)["Valor"] = "0"

    resultado = indicadores_territoriales(insumos, cargar_clasificaciones())

    fila = next(
        f
        for f in resultado
        if f["ID Clasificación"] == derivado and f["CUT homologado"] == "01101"
    )

    assert float(fila["Valor"]) == 0


def test_antartica_y_temporadas_incompatibles(insumos: list[dict[str, str]]) -> None:
    """Mantener el área antártica ausente y rechazar una temporada incoherente."""
    for fila in insumos:
        fila.update({"CUT homologado": "12202", "Comuna homologada": "Antártica"})

    resultado = indicadores_territoriales(insumos, cargar_clasificaciones())

    superficies = [
        (f["CUT homologado"], f["Valor"], f["Estado"])
        for f in resultado
        if f["ID Clasificación"] == SUPERFICIE
    ]
    assert superficies == [("12202", "NaN", "insumos_no_validos")]

    for fila in insumos:
        if fila["ID Clasificación"] == INCENDIOS:
            fila["Periodo"] = "2022-2024"

    resultado = indicadores_territoriales(insumos, cargar_clasificaciones())

    assert not any(f["ID Clasificación"] == TASA_INCENDIOS for f in resultado)


def test_exportacion_conserva_deficit_publicado_y_tasa_edificacion(
    insumos: list[dict[str, str]],
) -> None:
    """Exportar déficit publicado y permisos relativos conservando los insumos neutros."""
    clasificaciones = cargar_clasificaciones()
    publicado = _insumo(DEFICIT_PUBLICADO, "5", "viviendas por 100 hogares")
    publicado.update(
        anotaciones_csv(
            clasificaciones, "observatorio_publico", "minvu_deficit_por_100_hogares"
        )
    )
    insumos.append(publicado)

    resultado = indicadores_territoriales(insumos, clasificaciones)

    exportadas, _ = construir_matriz_icc(
        [publicado, *resultado], clasificaciones=clasificaciones
    )

    assert {f["ID Clasificación"] for f in resultado} == {
        SUPERFICIE,
        TASA_INCENDIOS,
        TASA_VIVIENDAS,
    }

    por_clave = {f["ID Clasificación"]: f for f in exportadas}
    assert len(por_clave) == len(exportadas)
    assert set(por_clave) == {DEFICIT_PUBLICADO, TASA_VIVIENDAS}
    assert por_clave[DEFICIT_PUBLICADO]["Valor"] == "5"
    assert por_clave[DEFICIT_PUBLICADO]["Sentido"] == "negativo"
    assert float(por_clave[TASA_VIVIENDAS]["Valor"]) == 20
    assert por_clave[TASA_VIVIENDAS]["Sentido"] == "positivo"

    assert indicadores_territoriales(insumos, {}) == []


def test_preparador_se_ejecuta_en_la_recoleccion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    insumos: list[dict[str, str]],
) -> None:
    """Comprobar que la recolección publica los derivados en sus matrices correspondientes."""
    insumos.append(_insumo(DEFICIT_PUBLICADO, "5", "viviendas por 100 hogares"))

    def recolectar(configuracion: ConfiguracionFuente) -> Path:
        """Publicar insumos simulados mediante el formato común de las fuentes."""
        observaciones = [
            Observacion(
                territorio=f["Comuna homologada"],
                codigo=f["CUT homologado"],
                variable=f["ID Indicador"],
                descripcion=f"Medida de {f['ID Indicador']}",
                valor=float(f["Valor"]),
                año=int(f["Año"]),
                periodo=f["Periodo"],
                identificador=f["ID Indicador"],
                unidad=f["Unidad"],
                fuente=f["Fuente"],
                url=f["URL Fuente"],
            )
            for f in insumos
        ]

        return guardar_observaciones(
            observaciones, configuracion, conjunto="observatorio_publico"
        )

    monkeypatch.setattr(recoleccion, "RAIZ", tmp_path)
    monkeypatch.setattr(
        recoleccion,
        "recolectores",
        lambda año: {"observatorio_publico": partial(recolectar)},
    )

    # Usamos una copia del registro canónico para aislar la publicación del estudio
    registro = {
        "version": 1,
        "variables": {
            k: v
            for k, v in cargar_clasificaciones().items()
            if k in (SUPERFICIE, DEFICIT_PUBLICADO, TASA_INCENDIOS, TASA_VIVIENDAS)
        },
        "datos_comunales": {},
    }

    ruta = tmp_path / "registro.json"
    ruta.write_text(json.dumps(registro), encoding="utf-8")

    monkeypatch.setattr(recoleccion, "ARCHIVO_CLASIFICACION", ruta)

    assert indicadores_territoriales in PREPARADORES_INDICADORES

    recoleccion.recolectar_datos(2024)

    directorio = tmp_path / "data/extracciones/2024"
    completa = pd.read_csv(directorio / "matriz_completa.csv")
    icc = pd.read_csv(directorio / "matriz_icc.csv")

    assert {SUPERFICIE, DEFICIT_PUBLICADO, TASA_INCENDIOS, TASA_VIVIENDAS} <= set(
        completa["ID Clasificación"]
    )
    assert {SUPERFICIE, TASA_INCENDIOS}.isdisjoint(icc["ID Clasificación"])
    assert set(icc["ID Clasificación"]) == {DEFICIT_PUBLICADO, TASA_VIVIENDAS}
