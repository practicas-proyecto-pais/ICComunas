"""Comprobar la clasificación nutricional y el redondeo de sus identidades."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_identidad_nutricional_publicada_respeta_redondeo() -> None:
    """Contrastar el compuesto con sus dos componentes en la extracción disponible."""
    archivo = (
        Path(__file__).resolve().parents[2]
        / "data/extracciones/2024/matriz_completa.csv"
    )
    if not archivo.exists():
        pytest.skip("La extracción anual no está publicada en este entorno.")

    datos = pd.read_csv(
        archivo,
        usecols=["ID Clasificación", "Unidad Territorial", "Periodo", "Valor"],
        dtype={"Periodo": str},
    )
    ids = [
        "observatorio_publico:junaeb_" + k
        for k in ("malnutricion_exceso", "obesidad", "sobrepeso")
    ]

    tabla = (
        datos.loc[datos["ID Clasificación"].isin(ids)]
        .pivot(
            index=["Unidad Territorial", "Periodo"],
            columns="ID Clasificación",
            values="Valor",
        )
        .reindex(columns=ids)
        .dropna()
    )

    assert not tabla.empty, (
        "Se requiere al menos una comuna y período con los tres datos."
    )
    np.testing.assert_allclose(
        tabla[ids[0]], tabla[ids[1]] + tabla[ids[2]], rtol=0, atol=1.01e-6
    )
