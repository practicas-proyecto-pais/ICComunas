"""Contratos de lectura y conversión de las fuentes del estudio."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src._io import leer_csv, leer_metadatos, tratar_datos_no_validos, validar_columnas


def test_csv_conserva_identificadores_y_ausencias(tmp_path: Path) -> None:
    """Conservar ceros iniciales, texto original y ausencias al leer con BOM."""
    ruta = tmp_path / "fuente.csv"
    ruta.write_text(" Pregunta , Valor \n001,4.20\n002,NaN\n", encoding="utf-8-sig")

    datos = leer_csv(ruta, ["Pregunta", "Valor"])

    assert list(datos.columns) == ["Pregunta", "Valor"]
    assert datos["Pregunta"].tolist() == ["001", "002"]
    assert datos.loc[0, "Valor"] == "4.20"
    assert datos["Valor"].isna().at[1]


@pytest.mark.parametrize("encabezado", ["Valor,Valor", "Valor, Valor "])
def test_csv_rechaza_encabezados_duplicados(tmp_path: Path, encabezado: str) -> None:
    """Detectar duplicados antes de que pandas les añada sufijos."""
    ruta = tmp_path / "duplicados.csv"
    ruta.write_text(f"{encabezado}\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="encabezados duplicados"):
        leer_csv(ruta)


def test_csv_rechaza_columnas_ausentes(tmp_path: Path) -> None:
    """Indicar el nombre de los campos obligatorios que faltan."""
    ruta = tmp_path / "incompleta.csv"
    ruta.write_text("Pregunta\n1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Valor"):
        leer_csv(ruta, ["Pregunta", "Valor"])


def test_validar_columnas_no_altera_la_fuente() -> None:
    """Validar sin eliminar campos adicionales ni cambiar los datos."""
    datos = pd.DataFrame({"Valor": [1.0], "Sentido": ["positivo"]})
    original = datos.copy(deep=True)

    validar_columnas(datos, ["Valor"])

    pd.testing.assert_frame_equal(datos, original)


def test_metadatos_admite_bom_y_sentido_nulo(tmp_path: Path) -> None:
    """Preservar atributos escalares y la ausencia explícita de sentido."""
    ruta = tmp_path / "preguntas.json"
    ruta.write_text(
        '{" 15 ": {"Descripción": "Abierta", "Sentido": null, "Orden": 15}}',
        encoding="utf-8-sig",
    )

    assert leer_metadatos(ruta) == {
        "15": {"Descripción": "Abierta", "Sentido": None, "Orden": 15}
    }


@pytest.mark.parametrize(
    ("contenido", "tipo_error", "mensaje"),
    [
        ("[]", TypeError, "objeto JSON"),
        ('{"1": []}', ValueError, "Metadatos inválidos"),
        ('{"1": {"Descripción": []}}', ValueError, "Metadatos inválidos"),
        ('{" ": {}}', ValueError, "Identificador vacío"),
        ('{"1": {}, " 1 ": {}}', ValueError, "duplicado"),
        ('{"1": {}, "1": {}}', ValueError, "duplicad"),
        (
            '{"1": {"Sentido": "positivo", "Sentido": "negativo"}}',
            ValueError,
            "duplicad",
        ),
    ],
)
def test_metadatos_rechaza_estructura_ambigua(
    tmp_path: Path, contenido: str, tipo_error: type[Exception], mensaje: str
) -> None:
    """Evitar pérdida silenciosa de identificadores o atributos JSON."""
    ruta = tmp_path / "invalido.json"
    ruta.write_text(contenido, encoding="utf-8")

    with pytest.raises(tipo_error, match=mensaje):
        leer_metadatos(ruta)


@pytest.mark.parametrize("lector", [leer_csv, leer_metadatos])
def test_archivo_ausente_no_se_sustituye(
    tmp_path: Path, lector: Callable[[str | Path], object]
) -> None:
    """Rechazar rutas inexistentes sin inventar una fuente vacía."""
    with pytest.raises(FileNotFoundError):
        lector(tmp_path / "ausente")


def test_conversion_numerica_conserva_nan_y_no_modifica_original() -> None:
    """Aceptar ausencias reales con la política estricta, sin imputarlas."""
    valores = pd.Series(["1.5", None, pd.NA, "  ", "7"], dtype="string")
    original = valores.copy(deep=True)

    resultado = tratar_datos_no_validos(valores, "error")

    np.testing.assert_allclose(resultado, [1.5, np.nan, np.nan, np.nan, 7.0])
    pd.testing.assert_series_equal(valores, original)


@pytest.mark.parametrize("valor", ["sin dato", "inf", "-inf", "1e999"])
def test_conversion_de_invalidos_es_explicita(valor: str) -> None:
    """Rechazar inválidos o conservarlos como ausencias según la política."""
    valores = pd.Series(["2", valor], dtype="string")

    with pytest.raises(ValueError, match="no numéricos o no finitos"):
        tratar_datos_no_validos(valores, "error")

    resultado = tratar_datos_no_validos(valores, "faltante")

    assert resultado.iloc[0] == 2.0
    assert pd.isna(resultado.iloc[1])
