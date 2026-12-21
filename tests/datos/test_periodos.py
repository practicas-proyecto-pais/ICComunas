"""Verificar excepciones por indicador, prioridad temporal y procedencia de los insumos."""

import json
from collections.abc import Callable
from copy import deepcopy
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from recoleccion_datos import recoleccion
from recoleccion_datos.fuentes import casen, observatorio_publico, sii
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
)
from recoleccion_datos.preparacion.clasificacion import (
    ARCHIVO_CLASIFICACION,
    cargar_clasificaciones,
    cargar_excepciones_temporales,
    cargar_registro,
)
from recoleccion_datos.preparacion.periodos import (
    ExcepcionesTemporales,
    periodo_admitido,
    seleccionar_periodos,
    validar_excepciones,
)

# isort: split


TASA = "corfo:corfo_proyectos_por_1000_empresas"
PROYECTOS = "corfo:corfo_proyectos_adjudicados"
EMPRESAS = "sii/empresas:sii_numero_de_empresas"


def test_excepciones_del_registro_admiten_el_periodo_y_sus_insumos() -> None:
    """Admitir el año adyacente declarado para cada indicador y sus insumos."""
    excepciones = cargar_excepciones_temporales(ARCHIVO_CLASIFICACION)
    clasificaciones = cargar_clasificaciones(ARCHIVO_CLASIFICACION)

    for clave, ficha in excepciones.items():
        estudio, admitido = ficha["año_estudio"], ficha["año_admitido"]
        assert abs(estudio - admitido) == 1
        assert ficha["motivo"].strip()

        for indicador in (clave, *ficha.get("insumos", [])):
            assert indicador in clasificaciones
            assert periodo_admitido(str(admitido), estudio, indicador, excepciones)


@pytest.fixture
def excepciones() -> ExcepcionesTemporales:
    """Autorizar una tasa con sus dos insumos del mismo año alternativo."""
    return {
        TASA: {
            "año_estudio": 2024,
            "año_admitido": 2023,
            "motivo": "El informe comunal verificado corresponde a 2023.",
            "insumos": [PROYECTOS, EMPRESAS],
        }
    }


def _fila(
    clave: str, periodo: str, codigo: str = "01101", valor: str = "10"
) -> dict[str, str]:
    """Definir una fila mínima con identidad y período observados."""
    return {
        "ID Clasificación": clave,
        "Periodo": periodo,
        "CUT homologado": codigo,
        "Valor": valor,
    }


@pytest.mark.parametrize(
    "periodo,clave,esperado",
    [
        ("2023", TASA, True),
        ("2023", EMPRESAS, True),
        ("2024", "otro:indicador", True),
        ("2023-2024", TASA, True),
        ("2023", "otro:indicador", False),
        ("2025", TASA, False),
        ("2023-01", TASA, False),
        ("2022-2023", TASA, False),
    ],
)
def test_admision_es_explicita_por_indicador(
    excepciones: ExcepcionesTemporales, periodo: str, clave: str, esperado: bool
) -> None:
    """Limitar la excepción al indicador, sus insumos y el año declarado."""
    assert periodo_admitido(periodo, 2024, clave, excepciones) is esperado


def test_seleccion_conserva_insumos_alternativos_sin_exportarlos_dos_veces(
    excepciones: ExcepcionesTemporales,
) -> None:
    """Conservar empresas 2023 para trazar la tasa y empresas 2024 como observación principal."""
    filas = [
        _fila(TASA, "2023"),
        _fila(PROYECTOS, "2023"),
        _fila(EMPRESAS, "2023"),
        _fila(EMPRESAS, "2024"),
        _fila("otro:indicador", "2023"),
    ]
    anteriores = deepcopy(filas)

    completas, indice, aplicadas = seleccionar_periodos(filas, 2024, excepciones)

    assert filas == anteriores
    assert [(f["ID Clasificación"], f["Periodo"]) for f in indice] == [
        (TASA, "2023"),
        (EMPRESAS, "2024"),
    ]
    assert len(completas) == 4
    assert aplicadas[0]["periodo_original"] == "2023"
    assert aplicadas[0]["año_estudio"] == 2024


@pytest.mark.parametrize(
    "periodo,valor", [("2024", "5"), ("2024", "NaN"), ("2023-2024", "5")]
)
def test_prioridad_del_periodo_principal_no_mezcla_comunas(
    excepciones: ExcepcionesTemporales, periodo: str, valor: str
) -> None:
    """Elegir un período para todo el indicador y preservar sus ausencias."""
    filas = [_fila(TASA, periodo, valor=valor), _fila(TASA, "2023", "01401")]

    completas, indice, aplicadas = seleccionar_periodos(filas, 2024, excepciones)

    assert completas == indice == filas[:1]
    assert aplicadas == []


@pytest.mark.parametrize(
    "cambio",
    [
        {"año_admitido": 2022},
        {"año_admitido": "2023"},
        {"año_estudio": True},
        {"motivo": " "},
        {"insumos": ["otra:variable"]},
        {"insumos": [EMPRESAS, EMPRESAS]},
        {"campo_ajeno": True},
    ],
)
def test_registro_rechaza_excepciones_invalidas(
    excepciones: ExcepcionesTemporales, cambio: dict[str, object]
) -> None:
    """Rechazar años, motivos e insumos que no definen una decisión replicable."""
    ficha = {**excepciones[TASA], **cambio}
    with pytest.raises((ValueError, TypeError)):
        validar_excepciones({TASA: ficha}, [TASA, PROYECTOS, EMPRESAS])


@pytest.mark.parametrize("habilitada", [False, True])
def test_api_conserva_el_año_alternativo_declarado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    habilitada: bool,
) -> None:
    """Evitar que el filtro temprano de la API descarte un período autorizado."""
    indicador = {"id": "prueba", "alcance": "comuna", "nombre": "Prueba"}
    recurso = {
        "generado": "edicion",
        "indicador": indicador,
        "valores": [
            {
                "nivel": "comuna",
                "periodo": str(año),
                "territorio": "Iquique",
                "codigo": "01101",
                "valor": 5,
            }
            for año in (2023, 2024)
        ],
    }

    ruta = tmp_path / "recurso.json"
    ruta.write_text(json.dumps(recurso), encoding="utf-8")

    monkeypatch.setattr(observatorio_publico, "descargar_archivo", lambda *args: ruta)

    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path / "tablas",
        directorio_cache=tmp_path / "cache",
        archivo_clasificacion=None,
    )
    excepciones_api: ExcepcionesTemporales = (
        {
            "observatorio_publico:prueba": {
                "año_estudio": 2024,
                "año_admitido": 2023,
                "motivo": "Período alternativo declarado.",
            }
        }
        if habilitada
        else {}
    )

    observaciones = list(
        observatorio_publico._observaciones(
            {"generado": "edicion", "indicadores": [indicador]},
            ("prueba",),
            configuracion,
            "https://example.org",
            2024,
            excepciones_api,
        )
    )

    assert [o.periodo for o in observaciones] == (
        ["2023", "2024"] if habilitada else ["2024"]
    )


def test_descargas_repetidas_conservan_observaciones_sin_confirmar_conflictos() -> None:
    """Unir copias iguales y conservar el estado si una fuente contradice una observación."""
    fila = {**_fila(TASA, "2023"), "Unidad Territorial": "Iquique"}
    reunidas: dict[tuple[str, str, str], dict[str, str]] = {}

    recoleccion._unir_fuente(reunidas, [fila])
    recoleccion._unir_fuente(reunidas, [dict(fila)])

    assert len(reunidas) == 1

    anterior = deepcopy(reunidas)
    with pytest.raises(ValueError, match="contradictorias"):
        recoleccion._unir_fuente(
            reunidas, [{**fila, "CUT homologado": "01401"}, {**fila, "Valor": "11"}]
        )

    assert reunidas == anterior


def test_casen_conserva_la_edicion_alternativa_y_su_procedencia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admitir solo el indicador CASEN autorizado y conservar el año de su publicación."""
    indicadores = [
        {"id": clave, "alcance": "comuna", "nombre": clave, "unidad": "%"}
        for clave in casen.INDICADORES
    ]
    catalogo = {"generado": "edicion", "indicadores": indicadores}
    archivos: dict[str, Path] = {}
    for indicador in indicadores:
        ruta = tmp_path / f"{indicador['id']}.json"
        ruta.write_text(
            json.dumps(
                {
                    "generado": "edicion",
                    "indicador": indicador,
                    "valores": [
                        {
                            "nivel": "comuna",
                            "periodo": "2023",
                            "territorio": "Iquique",
                            "codigo": "01101",
                            "valor": 5,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        archivos[ruta.name] = ruta

    ruta_catalogo = tmp_path / "catalogo.json"
    ruta_catalogo.write_text(json.dumps(catalogo), encoding="utf-8")
    archivos[ruta_catalogo.name] = ruta_catalogo

    registro = cargar_registro(ARCHIVO_CLASIFICACION)
    registro["excepciones_temporales"] = {
        "observatorio_publico:casen_pobreza_ingresos": {
            "año_estudio": 2024,
            "año_admitido": 2023,
            "motivo": "Edición alternativa declarada.",
        }
    }
    ruta_registro = tmp_path / "registro.json"
    ruta_registro.write_text(json.dumps(registro), encoding="utf-8")

    def descargar(url: str, nombre: str, configuracion: ConfiguracionFuente) -> Path:
        """Entregar recursos locales con dos indicadores de la misma edición."""
        return archivos[nombre]

    monkeypatch.setattr(casen, "descargar_archivo", descargar)
    monkeypatch.setattr(observatorio_publico, "descargar_archivo", descargar)

    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path / "casen_2024",
        directorio_cache=tmp_path / "cache",
        archivo_clasificacion=ruta_registro,
    )

    ruta = casen.recolectar_casen(configuracion, año=2024)

    datos = pd.read_csv(ruta, dtype=str)

    assert datos["ID Indicador"].tolist() == ["casen_pobreza_ingresos"]
    assert datos["Periodo"].tolist() == ["2023"]
    assert datos["Año"].tolist() == ["2023"]
    assert datos["URL Institución"].tolist() == [f"{casen.URL_PUBLICACION}-2023"]


def _archivos_sii(
    tmp_path: Path, tabla_sii: Callable[[list[str], list[list[str]]], str]
) -> dict[str, Path]:
    """Publicar un stock empresarial distinto en cada año para detectar cruces incorrectos."""
    empresas = tmp_path / "empresas.zip"
    encabezados = [
        "Año Comercial",
        "Región",
        "Provincia",
        "Comuna del domicilio o casa matriz",
        "Número de empresas",
    ]
    with ZipFile(empresas, "w") as archivo:
        archivo.writestr(
            "PUB_COMU.txt",
            tabla_sii(
                encabezados,
                [
                    ["2023", "Tarapacá", "Iquique", "Iquique", "20"],
                    ["2024", "Tarapacá", "Iquique", "Iquique", "100"],
                ],
            ),
        )
        archivo.writestr("PUB_TRAM5COMU.txt", tabla_sii(encabezados, []))
        archivo.writestr(
            "PUB_COMURUBR.txt", tabla_sii([*encabezados, "Rubro económico"], [])
        )
        archivo.writestr(
            "PUB_COMUACT.txt",
            tabla_sii(
                [
                    "Año Comercial",
                    "Comuna del domicilio o casa matriz",
                    "Actividad económica",
                    "Número de empresas",
                ],
                [],
            ),
        )

    inscripciones = tmp_path / "inscripciones.zip"
    with ZipFile(inscripciones, "w") as archivo:
        archivo.writestr(
            "PUB_primera_inscripcion.txt",
            tabla_sii(
                ["Año Comercial", "Comuna", "Categoría tributaria", "Número"],
                [["2024", "Iquique", "1", "3"]],
            ).encode("cp1252"),
        )

    return {"empresas": empresas, "inscripciones": inscripciones}


def _corfo_simulado(
    configuracion: ConfiguracionFuente, año: int, publicar_2024: bool
) -> Path:
    """Ofrecer 2024 solo en el caso que verifica su prioridad."""
    observaciones = []
    if año == 2023 or publicar_2024:
        observaciones.append(
            Observacion(
                territorio="Iquique",
                codigo="01101",
                variable="Proyectos",
                descripcion="Proyectos de convocatorias",
                identificador="corfo_proyectos_adjudicados",
                valor=2 if año == 2023 else 4,
                año=año,
                periodo=str(año),
                unidad="proyectos",
                fuente="CORFO",
                url="https://example.org/corfo",
            )
        )

    return guardar_observaciones(observaciones, configuracion, conjunto="corfo")


@pytest.mark.parametrize(
    "caso", ["alternativo", "prioridad_2024", "sin_excepcion", "registro_activo"]
)
def test_recoleccion_publica_el_periodo_y_registra_la_excepcion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    excepciones: ExcepcionesTemporales,
    caso: str,
    tabla_sii: Callable[[list[str], list[list[str]]], str],
) -> None:
    """Ejecutar la publicación anual con insumos reales del preparador y descargas simuladas."""
    archivos = _archivos_sii(tmp_path, tabla_sii)
    descargas: list[str] = []

    def descargar(url: str, nombre: str, configuracion: ConfiguracionFuente) -> Path:
        """Entregar ZIP locales sin llamadas de red y contar sus lecturas."""
        descargas.append(url)
        return archivos[url]

    def recolectores(año: int) -> dict[str, partial[Path] | partial[tuple[Path, Path]]]:
        """Mantener un único recolector SII que pueda leer años auxiliares del mismo ZIP."""
        return {
            "sii": partial(
                sii.recolectar_sii,
                año=año,
                url_empresas="empresas",
                url_inscripciones="inscripciones",
            ),
            "corfo": partial(
                _corfo_simulado, año=año, publicar_2024=caso == "prioridad_2024"
            ),
        }

    registro = cargar_registro(ARCHIVO_CLASIFICACION)
    politica = (
        cargar_excepciones_temporales(ARCHIVO_CLASIFICACION)
        if caso == "registro_activo"
        else excepciones
    )
    registro["excepciones_temporales"] = {} if caso == "sin_excepcion" else politica

    ruta = tmp_path / "registro.json"
    ruta.write_text(json.dumps(registro), encoding="utf-8")

    monkeypatch.setattr(sii, "descargar_archivo", descargar)
    monkeypatch.setattr(recoleccion, "recolectores", recolectores)
    monkeypatch.setattr(recoleccion, "ARCHIVO_CLASIFICACION", ruta)
    monkeypatch.setattr(recoleccion, "RAIZ", tmp_path)

    salida = recoleccion.recolectar_datos(2024)

    completa = pd.read_csv(salida.with_name("matriz_completa.csv"), dtype=str)
    icc = pd.read_csv(salida, dtype=str)
    tasa = icc.loc[icc["ID Clasificación"].eq(TASA)]

    configuracion = json.loads(
        salida.with_name("configuracion.json").read_text("utf-8")
    )

    assert sorted(descargas) == ["empresas", "inscripciones"]
    assert configuracion["año"] == 2024
    if caso in {"alternativo", "registro_activo"}:
        assert set(tasa["Periodo"]) == {"2023"}
        assert float(tasa.iloc[0]["Valor"]) == 100
        assert set(
            completa.loc[completa["ID Clasificación"].eq(EMPRESAS), "Periodo"]
        ) == {"2023", "2024"}
        aplicadas = configuracion["excepciones_temporales_aplicadas"]
        (aplicada,) = (f for f in aplicadas if f["ID Clasificación"] == TASA)
        assert aplicada["motivo"] == politica[TASA]["motivo"]
        assert set(aplicada["insumos"]) == {PROYECTOS, EMPRESAS}
    else:
        assert configuracion["excepciones_temporales_aplicadas"] == []
        assert set(completa["Periodo"]) == {"2024"}
        assert len(tasa) == (1 if caso == "prioridad_2024" else 0)
        if caso == "prioridad_2024":
            assert float(tasa.iloc[0]["Valor"]) == 40

    assert not salida.parent.with_name("recoleccion_2024_temp").exists()


def test_excepcion_no_se_extiende_a_otro_estudio(
    excepciones: ExcepcionesTemporales,
) -> None:
    """Mantener el año de estudio como condición para la tasa y sus insumos."""
    for clave in (TASA, PROYECTOS, EMPRESAS, "otra:variable"):
        assert not periodo_admitido("2023", 2025, clave, excepciones)
