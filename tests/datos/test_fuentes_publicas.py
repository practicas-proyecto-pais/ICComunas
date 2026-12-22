"""Validar identidad, ausencias y cruces de las fuentes complementarias."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from openpyxl import Workbook

from recoleccion_datos.fuentes import observatorio_publico
from recoleccion_datos.fuentes.censo import _acumular_bloque, _observaciones
from recoleccion_datos.fuentes.cplt import extraer_puntajes
from recoleccion_datos.fuentes.observatorio_publico import (
    _observaciones as _observaciones_op,
)
from recoleccion_datos.fuentes.retc import convertir_retc
from recoleccion_datos.fuentes.sies import convertir_matricula
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
    numero_publicado,
)

type ObjetoJSON = dict[str, Any]


def _observacion(valor: float | None = 0.0, periodo: str = "2024") -> Observacion:
    """Preparar una observación comunal con CUT y período explícitos."""
    return Observacion(
        territorio="Iquique",
        codigo="01101",
        variable="Indicador",
        subsistema="Economía",
        valor=valor,
        año=2024,
        periodo=periodo,
        identificador="prueba",
        unidad="personas",
        fuente="Prueba",
        url="https://example.org",
    )


def test_csv_conserva_cero_ausencias_y_cut(
    tmp_path: Path, leer_csv: Callable[[Path], list[dict[str, str]]]
) -> None:
    """Conservar ceros y ausencias sin convertir los códigos territoriales."""
    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path,
        directorio_cache=tmp_path,
        archivo_clasificacion=None,
    )

    destino = guardar_observaciones(
        [_observacion(), _observacion(None, "2025")], configuracion
    )

    filas = leer_csv(destino)

    assert filas[0]["Valor"] == "0.0"
    assert filas[0]["Código CUT"] == "01101"
    assert filas[0]["Sentido"] == "NaN"
    assert filas[1]["Valor"] == "NaN"


@pytest.mark.parametrize("unidad", ["porcentaje", "%"])
def test_csv_unifica_porcentajes_sin_cambiar_valores(
    tmp_path: Path, leer_csv: Callable[[Path], list[dict[str, str]]], unidad: str
) -> None:
    """Expresar ambas variantes de unidad como % conservando la medición publicada."""
    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path,
        directorio_cache=tmp_path,
        archivo_clasificacion=None,
    )

    destino = guardar_observaciones(
        [replace(_observacion(25), unidad=unidad)], configuracion
    )

    fila = leer_csv(destino)[0]

    assert fila["Unidad"] == "%"
    assert float(fila["Valor"]) == 25


def test_duplicado_no_reemplaza_csv_anterior(tmp_path: Path) -> None:
    """Rechazar mediciones duplicadas antes de reemplazar una salida válida."""
    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path,
        directorio_cache=tmp_path,
        archivo_clasificacion=None,
    )

    destino = guardar_observaciones([_observacion()], configuracion)

    anterior = destino.read_bytes()

    with pytest.raises(ValueError, match="duplicada"):
        guardar_observaciones([_observacion(), _observacion(8.0)], configuracion)

    assert destino.read_bytes() == anterior


@pytest.mark.parametrize(
    "valor,esperado", [("1.234,56", 1234.56), ("*", None), ("0", 0.0)]
)
def test_numero_publicado(valor: str, esperado: float | None) -> None:
    """Interpretar separadores locales y marcas de supresión sin imputar."""

    assert numero_publicado(valor) == esperado


def test_cruces_censo_conservan_universos_y_no_imputan_edad() -> None:
    """Respetar los universos de cálculo y la edad anonimizada del censo."""
    datos = pd.DataFrame(
        {
            "comuna": [1101, 1101, 1101, 1101, 1101],
            "edad": [30, 40, 20, -66, 10],
            "edad_quinquenal": [30, 40, 20, 25, 10],
            "sit_fuerza_trabajo": [1, 2, 3, 1, None],
            "escolaridad": [18, 12, 10, -99, 4],
            "cine11": [10, 6, 6, 9, 3],
            "p24_lug_resid5": [3, 2, 4, -99, 2],
        }
    )

    conteos = _acumular_bloque(datos, (9, 10, 11))

    observaciones = {
        registro.identificador: registro
        for registro in _observaciones(
            conteos, {"01101": "Iquique"}, "https://example.org"
        )
    }

    escolaridad = observaciones["censo_escolaridad_fuerza_trabajo"]
    assert escolaridad.valor == 15.0
    assert all(
        "revisar conteos" not in (o.descripcion or "").lower()
        for o in observaciones.values()
    )
    assert escolaridad.nombre_base is None and escolaridad.descripcion_base is None
    assert observaciones["censo_ocupados_postgrado"].valor == 50.0
    assert observaciones["censo_migracion_interna"].valor == 25.0
    # Conservamos la supresión de edad aunque exista un tramo quinquenal disponible
    assert observaciones["censo_profesionales_25_35"].valor is None
    assert observaciones["censo_profesionales_25_35"].estado == "edad_anonimizada"


@pytest.mark.parametrize("mayusculas", [False, True])
def test_cplt_excluye_tabla_comparativa_y_exige_anexo_completo(
    mayusculas: bool,
) -> None:
    """Extraer el anexo completo sin confundir la comparación entre períodos."""
    texto = " 1 Municipalidad de Iquique 97,02%\n 2 Municipalidad de Temuco 96,43%\n"
    texto += " 1 Municipalidad de Iquique 64,5% 97,0% 32,5\n"
    if mayusculas:
        texto = texto.upper()

    observaciones = extraer_puntajes(texto, 2025, "https://example.org", 2)

    assert [registro.valor for registro in observaciones] == [97.02, 96.43]
    assert observaciones[0].nivel == "municipalidad"

    with pytest.raises(ValueError, match="incompleto"):
        extraer_puntajes(texto, 2025, "https://example.org", 3)


def test_sies_suma_matriculas_y_conserva_nivel(tmp_path: Path) -> None:
    """Agregar matrículas universitarias por nivel y validar su año."""
    archivo = tmp_path / "matricula.csv"
    pd.DataFrame(
        {
            "AÑO": ["MAT_2026"] * 4,
            "COMUNA": ["Iquique"] * 4,
            "CLASIFICACIÓN INSTITUCIÓN NIVEL 1": ["Universidades"] * 3
            + ["Institutos Profesionales"],
            "NIVEL GLOBAL": ["Pregrado", "Pregrado", "Postgrado", "Pregrado"],
            "TOTAL MATRÍCULA": [2, 3, 1, 99],
        }
    ).to_csv(archivo, sep=";", encoding="cp1252", index=False)

    observaciones = convertir_matricula(archivo, "https://example.org", 2026)

    assert len(observaciones) == 2
    assert {registro.identificador: registro.valor for registro in observaciones} == {
        "sies_matricula_universitaria_postgrado": 1.0,
        "sies_matricula_universitaria_pregrado": 5.0,
    }
    assert {registro.territorio for registro in observaciones} == {"Iquique"}
    assert {registro.unidad for registro in observaciones} == {"matrículas"}

    with pytest.raises(ValueError, match="año"):
        convertir_matricula(archivo, "https://example.org", 2025)

    datos = pd.read_csv(archivo, sep=";", encoding="cp1252")
    datos = pd.concat([datos, datos.assign(AÑO="MAT_2024")], ignore_index=True)
    datos.to_csv(archivo, sep=";", encoding="latin-1", index=False)

    historicas = convertir_matricula(archivo, "https://example.org/historico", 2024)

    assert {fila.periodo for fila in historicas} == {"2024"}
    assert {fila.identificador: fila.valor for fila in historicas} == {
        "sies_matricula_universitaria_postgrado": 1.0,
        "sies_matricula_universitaria_pregrado": 5.0,
    }


def test_retc_separa_declarados_y_estimados_por_comuna_generadora(
    tmp_path: Path,
) -> None:
    """Agregar residuos por origen sin mezclar datos declarados y estimados."""
    libro = Workbook()
    hoja = libro.active

    assert hoja is not None

    hoja.append(
        [
            "año",
            "comuna",
            "codigo_unico_territorial",
            "cantidad_toneladas",
            "tipo_dato",
            "tratamiento_n1_name",
            "trazabilidad__comuna",
        ]
    )
    hoja.append([2025, "Iquique", 1101, 2, "Declarado", "Eliminación", "Alto Hospicio"])
    hoja.append([2025, "Iquique", 1101, 3, "Declarado", "Eliminación", "Alto Hospicio"])
    hoja.append([2025, "Iquique", 1101, 8, "Estimado", "Eliminación", "Alto Hospicio"])

    archivo = tmp_path / "residuos.xlsx"
    libro.save(archivo)

    observaciones = convertir_retc(archivo, "https://example.org", 2025, "residuos")

    assert len(observaciones) == 2
    assert {registro.estado: registro.valor for registro in observaciones} == {
        "agregado_fuente_Declarado": 5.0,
        "agregado_fuente_Estimado": 8.0,
    }
    assert {registro.territorio for registro in observaciones} == {"Iquique"}
    assert {registro.codigo for registro in observaciones} == {"01101"}
    assert {registro.nombre_base for registro in observaciones} == {"Eliminación"}
    assert all(registro.descripcion_base is None for registro in observaciones)


def test_retc_separa_contaminante_y_textos_del_recolector(tmp_path: Path) -> None:
    """Conservar el contaminante literal sin convertir la explicación de la suma en metadato oficial."""
    libro = Workbook()
    hoja = libro.active
    assert hoja is not None
    hoja.append(
        [
            "año",
            "comuna",
            "codigo_unico_territorial",
            "emision_retc",
            "contaminante_id",
            "contaminante",
            "origen_data",
        ]
    )
    hoja.append([2024, "Iquique", 1101, 3, 339, "PM10, primary", "RUEA"])
    hoja.append([2024, "Pica", 1405, 7, 339, None, "RUEA"])
    archivo = tmp_path / "emisiones.xlsx"
    libro.save(archivo)

    fila, sin_rotulo = convertir_retc(archivo, "https://example.org", 2024, "emisiones")
    assert sin_rotulo.nombre_base is None

    assert fila.nombre_base == "PM10, primary"
    assert fila.variable != fila.nombre_base
    assert fila.descripcion and fila.descripcion_base is None


def test_observatorio_recupera_textos_aunque_falte_la_medicion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configuracion_fuente: ConfiguracionFuente,
) -> None:
    """Separar los metadatos del catálogo y del recurso del valor numérico ausente."""
    catalogo = {
        "generado": "2024",
        "indicadores": [
            {"id": "pob", "alcance": "comuna", "nombre": "Población censada"}
        ],
    }
    recurso = {
        "generado": "2024",
        "indicador": {"id": "pob", "descripcion": "Personas censadas."},
        "valores": [
            {
                "periodo": "2024",
                "nivel": "comuna",
                "territorio": "Iquique",
                "codigo": "01101",
                "valor": None,
            }
        ],
    }
    archivo = tmp_path / "pob.json"
    archivo.write_text(json.dumps(recurso), encoding="utf8")
    monkeypatch.setattr(
        observatorio_publico, "descargar_archivo", lambda *args: archivo
    )

    (fila,) = _observaciones_op(
        catalogo, ("pob",), configuracion_fuente, "https://example.org", 2024
    )

    assert fila.valor is None
    assert fila.nombre_base == "Población censada"
    assert fila.descripcion_base == "Personas censadas."


def test_observatorio_rechaza_indicadores_regionales_antes_de_descargar(
    tmp_path: Path, configuracion_fuente: ConfiguracionFuente
) -> None:
    """Rechazar un indicador regional antes de solicitar su recurso."""
    configuracion = configuracion_fuente
    catalogo: ObjetoJSON = {
        "generado": "2026-11-05",
        "indicadores": [
            {"id": "sii_ventas", "alcance": "region"},
        ],
    }
    seleccion = ("sii_ventas",)

    with pytest.raises(ValueError, match="alcance comunal"):
        list(
            _observaciones_op(
                catalogo, seleccion, configuracion, "https://example.org", 2024
            )
        )

    assert list(tmp_path.iterdir()) == []


def test_observatorio_omite_climatologias_y_casen_separada(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configuracion_fuente: ConfiguracionFuente,
) -> None:
    """Consultar solo las series anuales y evitar las fuentes retiradas o separadas."""
    configuracion = configuracion_fuente
    catalogo = tmp_path / "catalogo.json"
    catalogo.write_text("{}", encoding="utf8")
    seleccion_obtenida: list[str] = []

    def observar(
        catalogo: ObjetoJSON, seleccion: tuple[str, ...], *argumentos: object
    ) -> Iterator[Observacion]:
        """Registrar las series solicitadas sin descargar sus recursos."""
        seleccion_obtenida.extend(seleccion)
        yield _observacion()

    monkeypatch.setattr(
        observatorio_publico,
        "cargar_clasificaciones",
        lambda archivo: {
            "observatorio_publico:arclim_agua_riesgo": {},
            "observatorio_publico:casen_pobreza_ingresos": {},
            "observatorio_publico:poblacion_estimada": {},
        },
    )
    monkeypatch.setattr(
        observatorio_publico, "descargar_archivo", lambda *argumentos: catalogo
    )
    monkeypatch.setattr(
        observatorio_publico, "cargar_excepciones_temporales", lambda archivo: {}
    )
    monkeypatch.setattr(observatorio_publico, "_observaciones", observar)

    observatorio_publico.recolectar_observatorio_actualizado(
        configuracion, "https://example.org", 2024
    )

    assert seleccion_obtenida == ["poblacion_estimada"]
