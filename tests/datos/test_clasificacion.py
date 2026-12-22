"""Validar la separación entre indicadores y atributos comunales en la recolección."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from recoleccion_datos.preparacion.clasificacion import (
    ARCHIVO_CLASIFICACION,
    anotaciones_csv,
    cargar_clasificaciones,
    cargar_registro,
    completar_metadatos,
    enriquecer_registro,
    identificadores_fuente,
    validar_ficha,
)


@pytest.fixture
def registro_separado(tmp_path: Path) -> Path:
    """Crear una configuración con un indicador y un atributo de la misma fuente."""
    registro = {
        "version": 1,
        "variables": {
            "observatorio_publico:indicador": {
                "Nombre": "Indicador publicado",
                "Descripción": "Definición publicada del indicador.",
                "Subsistema": "Sociedad",
                "Categoría": "Movilidad Social",
                "Sentido": "positivo",
                "En estudio 2016": False,
            }
        },
        "datos_comunales": {
            "observatorio_publico:poblacion": {
                "Nombre": "Población",
                "Descripción": "Personas censadas en la comuna.",
                "Subsistema": "Sociedad",
                "Grupo de revisión": "Población censada y estimada",
                "Comentarios de clasificación": "Conservar como atributo de contexto.",
                "En estudio 2016": False,
            }
        },
    }

    archivo = tmp_path / "clasificacion.json"
    archivo.write_text(json.dumps(registro), encoding="utf-8")
    return archivo


def test_recolectores_incluyen_datos_comunales_y_conservan_anotaciones(
    registro_separado: Path,
) -> None:
    """Mantener la descarga de ambos apartados y el contexto de los atributos comunales."""
    clasificaciones = cargar_clasificaciones(registro_separado)

    assert identificadores_fuente(clasificaciones, "observatorio_publico") == (
        "indicador",
        "poblacion",
    )

    anotaciones = anotaciones_csv(clasificaciones, "observatorio_publico", "poblacion")
    assert anotaciones == {
        "Subsistema": "Sociedad",
        "Categoría": "NaN",
        "Sentido": "neutro",
        "Grupo de revisión": "Población censada y estimada",
        "Comentarios de clasificación": "Conservar como atributo de contexto.",
        "En estudio 2016": "false",
    }


def test_salida_enriquecida_separa_perfil_e_indicadores(
    registro_separado: Path,
) -> None:
    """Conservar las decisiones del dato comunal al unir sus metadatos publicados."""
    registro = cargar_registro(registro_separado)
    filas = [
        {
            "ID Clasificación": "observatorio_publico:poblacion",
            "Variable": "Población censada",
            "Descripción": "Personas censadas en la comuna.",
            "Unidad": "personas",
            "Periodo": "2024",
            "Fuente": "INE",
            "URL Fuente": "https://example.org/datos",
        }
    ]

    salida = enriquecer_registro(registro, filas, [])

    variables = salida["variables"]
    comunales = salida["datos_comunales"]

    assert isinstance(variables, dict) and isinstance(comunales, dict)
    assert set(variables) == {"observatorio_publico:indicador"}

    ficha = comunales["observatorio_publico:poblacion"]
    assert ficha["Nombre"] == "Población"
    assert ficha["Descripción"] == "Personas censadas en la comuna."

    assert ficha["Fuente"] == "INE"
    assert "Grupo de revisión" not in ficha
    assert "Comentarios de clasificación" not in ficha

    assert ficha["En estudio 2016"] is False
    assert (
        "Variable" not in ficha and "Sentido" not in ficha and "Categoría" not in ficha
    )

    assert registro == json.loads(registro_separado.read_text(encoding="utf-8"))


@pytest.mark.parametrize("conflicto", ["clave_repetida", "nombre_repetido"])
def test_rechaza_pertenencias_o_nombres_ambiguos(
    registro_separado: Path, conflicto: str
) -> None:
    """Impedir que un indicador tenga dos funciones o que dos atributos se fusionen por nombre."""
    registro = json.loads(registro_separado.read_text(encoding="utf-8"))
    ficha = registro["datos_comunales"]["observatorio_publico:poblacion"]
    clave = (
        "observatorio_publico:indicador"
        if conflicto == "clave_repetida"
        else "observatorio_publico:otra_poblacion"
    )
    registro["datos_comunales"][clave] = dict(ficha)
    registro_separado.write_text(json.dumps(registro), encoding="utf-8")

    with pytest.raises(ValueError, match="ambos apartados|deben ser únicos"):
        cargar_registro(registro_separado)


@pytest.mark.parametrize(
    "cambio",
    [{"Nombre": None}, {"Nombre": " "}, {"En estudio 2016": "false"}],
)
def test_rechaza_metadatos_comunales_invalidos(
    registro_separado: Path, cambio: dict[str, str | None]
) -> None:
    """Exigir un título utilizable y conservar el tipo booleano de la marca de 2016."""
    registro = json.loads(registro_separado.read_text(encoding="utf-8"))
    registro["datos_comunales"]["observatorio_publico:poblacion"].update(cambio)
    registro_separado.write_text(json.dumps(registro), encoding="utf-8")

    with pytest.raises(ValueError):
        cargar_registro(registro_separado)


def test_esquema_del_registro_vigente() -> None:
    """Validar indicadores y datos comunales, incluida la documentación de las emisiones."""
    registro = cargar_registro(ARCHIVO_CLASIFICACION)

    for apartado in ("variables", "datos_comunales"):
        fichas = registro[apartado]
        assert isinstance(fichas, dict)
        for clave, ficha in fichas.items():
            assert ficha["Nombre"].strip() and ficha["Descripción"].strip()
            assert isinstance(ficha["En estudio 2016"], bool)
            assert "Unidad" not in ficha
            for campo in ("Nombre", "Descripción"):
                texto = ficha[campo].casefold()
                assert "comentarios de clasificación" not in texto
                assert "grupo de revisión" not in texto
            if clave.startswith("retc/emisiones:"):
                assert "toneladas" in ficha["Comentarios de clasificación"]


@pytest.mark.parametrize("comunal", [False, True])
def test_grupo_y_comentarios_son_opcionales(
    registro_separado: Path, comunal: bool
) -> None:
    """Admitir fichas sin grupo ni comentarios de clasificación."""
    registro = cargar_registro(registro_separado)
    fichas = registro["datos_comunales" if comunal else "variables"]
    assert isinstance(fichas, dict)

    clave, ficha = next(iter(fichas.items()))
    ficha.pop("Grupo de revisión", None)
    ficha.pop("Comentarios de clasificación", None)

    assert validar_ficha(ficha, clave, comunal=comunal) == ficha


@pytest.mark.parametrize(
    "campo", ["Nombre", "Descripción", "En estudio 2016", "Sentido"]
)
@pytest.mark.parametrize("valor", [None, "", "ausente"])
def test_rechaza_ficha_incompleta(
    registro_separado: Path, campo: str, valor: str | None
) -> None:
    """Rechazar claves obligatorias ausentes, textos vacíos y tipos incompatibles."""
    registro = cargar_registro(registro_separado)
    assert isinstance(registro["variables"], dict)

    clave, ficha = next(iter(registro["variables"].items()))
    if valor == "ausente":
        ficha.pop(campo)
    else:
        ficha[campo] = valor

    with pytest.raises(ValueError):
        validar_ficha(ficha, clave)


@pytest.mark.parametrize(
    "cambio",
    [
        {"Sentido": "creciente"},
        {"Categoría": "Transparencia"},
        {"Subsistema": "Inventado"},
    ],
)
def test_rechaza_asignaciones_fuera_del_esquema(
    registro_separado: Path, cambio: dict[str, str]
) -> None:
    """Comprobar sentidos admitidos y coherencia entre categoría y subsistema."""
    registro = cargar_registro(registro_separado)
    assert isinstance(registro["variables"], dict)

    clave, ficha = next(iter(registro["variables"].items()))
    ficha.update(cambio)

    with pytest.raises(ValueError):
        validar_ficha(ficha, clave)


@pytest.mark.parametrize("nulo", [False, True])
@pytest.mark.parametrize("campo", ["Nombre", "Descripción"])
def test_join_completa_solo_campos_ausentes_o_nulos(
    registro_separado: Path, nulo: bool, campo: str
) -> None:
    """Unir por clave exacta, preservar textos existentes y no agregar nuevas variables."""
    registro = cargar_registro(registro_separado)
    assert isinstance(registro["variables"], dict)

    ficha = registro["variables"]["observatorio_publico:indicador"]
    if nulo:
        ficha[campo] = None
    else:
        ficha.pop(campo)

    original = deepcopy(registro)
    filas = [
        {
            "ID Clasificación": clave,
            "Variable": nombre,
            "Descripción": "Otra definición de la fuente.",
        }
        for clave, nombre in (
            ("otra_fuente:indicador", "Nombre de otra fuente"),
            ("observatorio_publico:indicador", "Nombre obtenido de la extracción"),
        )
    ]

    actualizado = completar_metadatos(registro, filas)

    assert isinstance(actualizado["variables"], dict)
    completada = actualizado["variables"]["observatorio_publico:indicador"]
    assert completada["Nombre"] == (
        "Nombre obtenido de la extracción"
        if campo == "Nombre"
        else "Indicador publicado"
    )
    assert completada["Descripción"] == (
        "Otra definición de la fuente."
        if campo == "Descripción"
        else "Definición publicada del indicador."
    )

    assert "otra_fuente:indicador" not in actualizado["variables"]
    assert registro == original

    assert completar_metadatos(actualizado, filas) == actualizado


@pytest.mark.parametrize("conflicto", [False, True])
def test_join_rechaza_descripcion_sin_respaldo_univoco(
    registro_separado: Path, conflicto: bool
) -> None:
    """No rellenar un texto obligatorio si falta o tiene candidatos contradictorios."""
    registro = cargar_registro(registro_separado)
    assert isinstance(registro["variables"], dict)

    registro["variables"]["observatorio_publico:indicador"]["Descripción"] = None
    filas = [
        {"ID Clasificación": "observatorio_publico:indicador", "Descripción": texto}
        for texto in (["Primera definición", "Otra definición"] if conflicto else [])
    ]

    with pytest.raises(ValueError, match="Descripción.*origen único"):
        completar_metadatos(registro, filas)


def test_textos_del_registro_identifican_variables_distintas() -> None:
    """Conservar nombres únicos y descripciones distintas de sus rótulos."""
    registro = cargar_registro(ARCHIVO_CLASIFICACION)
    nombres = []

    for apartado in ("variables", "datos_comunales"):
        fichas = registro[apartado]
        assert isinstance(fichas, dict)
        for ficha in fichas.values():
            nombre, descripcion = ficha["Nombre"], ficha["Descripción"]
            nombres.append(nombre)

            assert nombre != descripcion

    assert len(nombres) == len(set(nombres))


@pytest.mark.parametrize("reemplazada", [False, True])
def test_historial_distingue_alternativas_de_reemplazos(
    registro_separado: Path, reemplazada: bool
) -> None:
    """Exigir que la marca de reemplazo coincida con los reemplazos declarados."""
    registro = json.loads(registro_separado.read_text(encoding="utf-8"))
    ficha = {
        "Variables 2016": ["Indicador original"],
        "Estado": "reformulada" if reemplazada else "sin actualización implementada",
        "Motivo": "Se revisaron las alternativas disponibles.",
        "Reemplazada": reemplazada,
        "Reemplazos": ["observatorio_publico:indicador"] if reemplazada else [],
        "Alternativas recopiladas": ["observatorio_publico:poblacion"],
        "Referencias": [],
    }
    registro["desactualizadas"] = {"original": ficha}
    registro_separado.write_text(json.dumps(registro), encoding="utf-8")
    assert (
        cargar_registro(registro_separado)["desactualizadas"]
        == registro["desactualizadas"]
    )

    ficha["Reemplazada"] = not reemplazada
    registro_separado.write_text(json.dumps(registro), encoding="utf-8")
    with pytest.raises(ValueError):
        cargar_registro(registro_separado)
