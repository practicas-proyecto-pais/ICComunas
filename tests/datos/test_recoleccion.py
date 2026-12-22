"""Verificar la CLI anual, los rangos y las cinco salidas esenciales del estudio."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from recoleccion_datos import __main__ as cli
from recoleccion_datos import recoleccion as modulo
from recoleccion_datos.fuentes.senapred import convertir_resultados
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    FuenteAusente,
    Observacion,
    guardar_observaciones,
)
from recoleccion_datos.preparacion.clasificacion import enriquecer_registro
from recoleccion_datos.preparacion.periodos import incluye_año

# isort: split

# isort: split


# isort: split

# isort: split


def test_metadatos_omiten_conteos_y_catalogos_auxiliares(tmp_path: Path) -> None:
    """Leer observaciones anuales y auxiliares sin tratar sus tablas de apoyo como indicadores."""
    fuentes = tmp_path / "tablas"
    for carpeta, nombre, contenido in (
        ("censo_2024", "conteos_cobertura.csv", "CUT,personas_15_mas\n01101,100\n"),
        ("sinim_observatorio", "variables.csv", "id,nombre\nindicador,Definición\n"),
        (
            "corfo__2023/corfo",
            "indicadores.csv",
            "ID Indicador,Variable,Descripción\ncorfo_proyectos_adjudicados,Proyectos,Conteo anual\n",
        ),
        (
            "censo_2024",
            "indicadores.csv",
            "ID Indicador,Variable,Descripción\ncenso_migracion_interna,Migración,Proporción comunal\n",
        ),
    ):
        destino = fuentes / carpeta
        destino.mkdir(parents=True, exist_ok=True)
        (destino / nombre).write_text(contenido, encoding="utf-8")

    metadatos = list(modulo._metadatos_fuentes(tmp_path))

    assert {fila["ID Clasificación"] for fila in metadatos} == {
        "censo:censo_migracion_interna",
        "corfo:corfo_proyectos_adjudicados",
    }
    assert len(metadatos) == 2
    assert {fila["Descripción"] for fila in metadatos} == {
        "Proporción comunal",
        "Conteo anual",
    }


@pytest.mark.parametrize("entrada", ["archivo", "directorio", "modulo"])
def test_entradas_cli(entrada: str, tmp_path: Path) -> None:
    """Invocar la misma CLI como archivo, directorio o módulo del paquete."""
    raiz = Path(modulo.__file__).resolve().parents[1]
    argumentos = {
        "archivo": [str(Path(modulo.__file__).resolve())],
        "directorio": [str(raiz / "recoleccion_datos")],
        "modulo": ["-m", "recoleccion_datos"],
    }

    resultado = subprocess.run(
        [sys.executable, *argumentos[entrada], "--help"],
        cwd=raiz if entrada == "modulo" else tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "uv run python recoleccion_datos" in resultado.stdout
    assert "ImportError" not in resultado.stderr


@pytest.mark.parametrize(
    ("periodo", "esperado"),
    [
        ("2024", True),
        ("2023-2024", True),
        ("2024–2025", True),
        ("1980-2010", False),
        ("2035-2065", False),
        ("2024-01", False),
        ("2024-01-01/2024-09-30", True),
        ("2023-12-01/2024-02-29", True),
        ("2024-02-30/2024-09-30", False),
        ("2024-09-30/2024-01-01", False),
        ("2023-01-01/2023-09-30", False),
        ("2025", False),
        ("2025-2023", False),
        ("Histórico", False),
    ],
)
def test_periodos_inclusivos(periodo: str, esperado: bool) -> None:
    """Incluir intervalos anuales que contienen el año solicitado y excluir meses."""
    assert incluye_año(periodo, 2024) == esperado


def _descargar(
    configuracion: ConfiguracionFuente,
    valor: float = 5,
    nombre: str = "Población censada",
    descripcion: str | None = "Población comunal publicada por el INE.",
) -> Path:
    """Producir una fuente local con años, temporadas y un mes para probar la entrada pública."""
    return guardar_observaciones(
        [
            Observacion(
                territorio="IQUIQUE",
                codigo="01101",
                variable=nombre,
                nombre_base=nombre,
                descripcion_base=descripcion,
                valor=valor,
                año=2024,
                periodo=periodo,
                identificador="poblacion",
                unidad="personas",
                descripcion=descripcion,
                fuente="INE",
                url="https://example.org/datos",
                url_institucion="https://example.org",
            )
            for periodo in ("2024", "2023-2024", "2024-01", "2023")
        ],
        configuracion,
        conjunto="observatorio_publico",
    )


def test_recoleccion_reemplaza_resultados_conserva_procedencia_y_continua_fallos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verificar las salidas reales y su reemplazo después de una ausencia de otra fuente."""
    registro = tmp_path / "clasificacion.json"
    registro.write_text(
        json.dumps(
            {
                "version": 1,
                "variables": {},
                "desactualizadas": {
                    "historica": {
                        "Variables 2016": ["Indicador histórico"],
                        "Estado": "descartada",
                        "Motivo": "Sin datos comparables.",
                        "Reemplazada": False,
                        "Reemplazos": [],
                        "Alternativas recopiladas": [],
                        "Referencias": [],
                    }
                },
                "datos_comunales": {
                    "observatorio_publico:poblacion": {
                        "Nombre": "Población",
                        "Subsistema": "Sociedad",
                        "Grupo de revisión": "Población censada y estimada",
                        "Comentarios de clasificación": "Usar como contexto comunal.",
                        "En estudio 2016": False,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(modulo, "RAIZ", tmp_path)
    monkeypatch.setattr(modulo, "ARCHIVO_CLASIFICACION", registro)

    def fallar(configuracion: ConfiguracionFuente) -> Path:
        """Simular una publicación ausente sin afectar la fuente disponible."""
        raise FuenteAusente("La fuente carece de datos de 2024")

    monkeypatch.setattr(
        modulo,
        "recolectores",
        lambda año: {
            "observatorio_publico": partial(_descargar),
            "ausente": partial(fallar),
        },
    )

    entrada_icc = modulo.recolectar_datos(2024)

    assert entrada_icc.name == "matriz_icc.csv"
    matriz = entrada_icc.with_name("matriz_completa.csv")
    assert {p.name for p in matriz.parent.iterdir()} == {
        "matriz_completa.csv",
        "matriz_icc.csv",
        "configuracion.json",
        "datos_comunas.json",
        "datos_comunas.procedencia.json",
    }

    with matriz.open(encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        filas = list(lector)

        assert (lector.fieldnames or [])[:3] == [
            "Unidad Territorial",
            "Código CUT",
            "Nivel Territorial",
        ]

    assert {f["Periodo"] for f in filas} == {"2024", "2023-2024"}
    assert all("Archivo de origen" not in f for f in filas)
    assert json.loads(
        matriz.with_name("datos_comunas.json").read_text(encoding="utf-8")
    ) == {"Iquique": {"Codigo": "01101", "Población": 5.0}}

    configuracion = json.loads(
        matriz.with_name("configuracion.json").read_text(encoding="utf-8")
    )

    assert configuracion["fuentes"]["ausente"]["estado"] == "ausente"
    assert configuracion["clasificacion"]["variables"] == {}

    ficha = configuracion["clasificacion"]["datos_comunales"][
        "observatorio_publico:poblacion"
    ]
    assert ficha["Nombre"] == "Población"
    assert ficha["Descripción"] == "Población comunal publicada por el INE."

    assert ficha["Nombre base"] == "Población censada"
    assert ficha["Descripción base"] == ficha["Descripción"]
    registro_inicial = registro.read_bytes()
    manual = json.loads(registro_inicial)["datos_comunales"][
        "observatorio_publico:poblacion"
    ]
    assert "Nombre base" not in manual and "Descripción base" not in manual
    assert manual["Nombre"] == "Población"
    assert manual["Descripción"] == ficha["Descripción"]

    assert ficha["Unidad"] == "personas"
    assert ficha["Periodo"] == ["2023-2024", "2024"]
    assert ficha["Fuente"] == "INE"
    assert ficha["URL Fuente"] == "https://example.org/datos"

    assert ficha["Subsistema"] == "Sociedad"
    assert manual["Grupo de revisión"] == "Población censada y estimada"
    assert manual["Comentarios de clasificación"] == "Usar como contexto comunal."
    assert "historica" in json.loads(registro_inicial)["desactualizadas"]
    assert "desactualizadas" not in configuracion["clasificacion"]
    assert "Grupo de revisión" not in ficha
    assert "Comentarios de clasificación" not in ficha
    assert ficha["En estudio 2016"] is False
    assert "Categoría" not in ficha and "Sentido" not in ficha

    assert (
        "Variable"
        not in json.loads(registro.read_text(encoding="utf-8"))["datos_comunales"][
            "observatorio_publico:poblacion"
        ]
    )

    assert configuracion["matriz_icc"]["observaciones"] == 0
    assert configuracion["matriz_icc"]["exclusiones"] == [
        {
            "variable": "observatorio_publico:poblacion",
            "motivos": ["sin_categoria", "sin_sentido_positivo_o_negativo"],
            "observaciones": 2,
        }
    ]
    with entrada_icc.open(encoding="utf-8", newline="") as archivo:
        assert list(csv.DictReader(archivo)) == []

    procedencia = matriz.with_name("datos_comunas.procedencia.json").read_text(
        encoding="utf-8"
    )

    assert "https://example.org/datos" in procedencia
    assert not (matriz.parent.parent / "recoleccion_2024_temp").exists()

    monkeypatch.setattr(
        modulo,
        "recolectores",
        lambda año: {
            "observatorio_publico": partial(
                _descargar, valor=7, nombre="Habitantes", descripcion=None
            ),
        },
    )

    modulo.recolectar_datos(2024)

    assert registro.read_bytes() == registro_inicial
    segunda = json.loads(matriz.with_name("configuracion.json").read_bytes())
    actual = segunda["clasificacion"]["datos_comunales"][
        "observatorio_publico:poblacion"
    ]
    fuentes = json.loads(
        matriz.with_name("datos_comunas.procedencia.json").read_bytes()
    )
    for salida in (actual, *fuentes["comunas"]["Iquique"]["Población"]):
        assert salida["Nombre"] == manual["Nombre"]
        assert salida["Descripción"] == manual["Descripción"]
        assert salida["Nombre base"] == "Habitantes"
        assert salida["Descripción base"] is None

    with matriz.open(encoding="utf-8", newline="") as archivo:
        assert {
            (f["Nombre base"], f["Descripción base"]) for f in csv.DictReader(archivo)
        } == {("Habitantes", "NaN")}

    assert (
        json.loads(matriz.with_name("datos_comunas.json").read_text(encoding="utf-8"))[
            "Iquique"
        ]["Población"]
        == 7
    )


def test_senapred_conserva_ronda_y_año_individual() -> None:
    """Incluir una aplicación de 2025 en la ronda declarada 2024–2025."""
    filas = convertir_resultados(
        {
            "features": [
                {
                    "attributes": {
                        "comuna": "Iquique",
                        "cut_com": "01101",
                        "c2_aplica": 2025,
                        "c2_icfsr": 0.25,
                        "c2_ot": 10,
                        "c2_cc": 5,
                        "c2_soc": 4,
                        "c2_gob": 6,
                        "c2_informe": "https://example.org/informe.pdf",
                    }
                }
            ]
        },
        "https://example.org/senapred",
    )

    assert len(filas) == 5
    assert all(f.periodo == "2024-2025" and f.año == 2025 for f in filas)
    assert filas[0].valor == 0.25
    assert filas[0].nombre_base == "c2_icfsr"
    assert filas[0].descripcion_base is None


def test_configuracion_enriquece_por_clave_exacta_sin_alterar_decisiones() -> None:
    """Conservar fuentes homónimas, nombres ICC y variables ausentes o sin clasificar."""
    registro: dict[str, object] = {
        "version": 1,
        "variables": {
            "fuente_a:puntaje": {
                "Nombre": "Puntaje publicado",
                "Descripción": "Descripción de fuente_a",
                "En estudio 2016": False,
                "Subsistema": "Sociedad",
                "Categoría": "Movilidad Social",
                "Sentido": "positivo",
                "Nombre ICC": "Nombre elegido",
                "Grupo de revisión": "Puntajes relacionados",
                "Comentarios de clasificación": "Decisión de clasificación",
            },
            "fuente_b:puntaje": {
                "Nombre": "Puntaje publicado",
                "Descripción": "Descripción de fuente_b",
                "En estudio 2016": False,
                "Subsistema": "Resiliencia territorial",
                "Categoría": "Exposición a Riesgos",
                "Sentido": "negativo",
            },
            "fuente_ausente:puntaje": {
                "Nombre": "Puntaje sin observaciones",
                "Descripción": "Definición conservada sin observaciones del año.",
                "En estudio 2016": False,
                "Subsistema": None,
                "Categoría": None,
                "Sentido": "neutro",
            },
        },
    }
    original = json.loads(json.dumps(registro))
    filas = [
        {
            "ID Clasificación": f"{fuente}:puntaje",
            "Variable": "Puntaje publicado",
            "Descripción": f"Descripción de {fuente}",
            "Unidad": "NaN",
            "Periodo": "2024-2025",
            "Fuente": fuente,
            "URL Fuente": f"https://example.org/{fuente}/datos",
        }
        for fuente in ("fuente_a", "fuente_b", "fuente_nueva")
    ]

    filas[0]["Nombre base"] = "Original A"
    filas[1]["Nombre base"] = "Original B"
    filas.append({**filas[1], "Nombre base": "Original C"})

    salida = enriquecer_registro(
        registro,
        filas,
        [{"ID Clasificación": "fuente_a:puntaje", "Variable": "Nombre elegido (%)"}],
    )

    variables = salida["variables"]
    assert isinstance(variables, dict)
    assert variables["fuente_a:puntaje"]["Variable"] == "Nombre elegido (%)"
    assert variables["fuente_a:puntaje"]["Nombre ICC"] == "Nombre elegido"
    for ficha in variables.values():
        assert "Grupo de revisión" not in ficha
        assert "Comentarios de clasificación" not in ficha

    assert variables["fuente_b:puntaje"]["Descripción"] == "Descripción de fuente_b"
    assert variables["fuente_a:puntaje"]["Nombre base"] == "Original A"
    assert variables["fuente_b:puntaje"]["Nombre base"] == ["Original B", "Original C"]
    assert variables["fuente_b:puntaje"]["Sentido"] == "negativo"
    assert variables["fuente_b:puntaje"]["Unidad"] is None

    assert variables["fuente_ausente:puntaje"]["Nombre base"] is None
    assert variables["fuente_ausente:puntaje"]["Descripción base"] is None
    assert variables["fuente_ausente:puntaje"]["Variable"] is None
    assert variables["fuente_ausente:puntaje"]["Periodo"] is None

    assert variables["fuente_nueva:puntaje"]["Fuente"] == "fuente_nueva"
    assert variables["fuente_nueva:puntaje"]["Subsistema"] is None
    assert variables["fuente_nueva:puntaje"]["Categoría"] is None
    assert variables["fuente_nueva:puntaje"]["Sentido"] is None

    assert registro == original


def test_cli_recibe_solo_el_año(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Invocar la API con un único año sin realizar preguntas."""
    llamados = []

    def recolectar(año: int) -> Path:
        """Guardar el año recibido por la CLI."""
        llamados.append(año)
        return tmp_path / "matriz_icc.csv"

    monkeypatch.setattr(cli, "recolectar_datos", recolectar)

    assert cli.main(["2024"]) == 0
    assert llamados == [2024]

    with pytest.raises(SystemExit):
        cli.main(["2023", "2024"])
