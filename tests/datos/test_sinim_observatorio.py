"""Verificar el enlace estable de SINIM y la conversión de sus variables municipales."""

import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from recoleccion_datos.fuentes import sinim
from recoleccion_datos.fuentes.sinim import _identificador
from recoleccion_datos.infraestructura.configuracion import recolectores
from recoleccion_datos.infraestructura.observaciones import ConfiguracionFuente
from recoleccion_datos.preparacion.clasificacion import cargar_clasificaciones

URL = "https://observatoriopublico.cl/datos/sinim.zip"


def test_url_sinim_no_depende_de_la_fecha_de_publicacion() -> None:
    """Usar el mismo enlace permanente para el estudio anual y sus insumos auxiliares."""
    assert recolectores(2024)["sinim_observatorio"].keywords["url"] == URL
    assert recolectores(2023)["sinim_observatorio"].keywords["url"] == URL


@pytest.mark.parametrize("binario", ["0", "1", "2"])
def test_conversion_conserva_periodos_y_valida_binarios(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binario: str
) -> None:
    """Leer períodos publicados y conservar versión, archivo y URL del paquete."""
    archivo = tmp_path / "sinim.zip"
    with ZipFile(archivo, "w") as zipfile:
        zipfile.writestr(
            "variables.csv",
            "codigo,nombre,descripcion,unidad,unidad_nombre\n"
            "ITER010,Recepción definitiva,Proporción de roles,%,porcentaje\n"
            "MAEPR,Plan regulador,Existencia del plan,S-N,SI/NO\n",
        )
        zipfile.writestr(
            "valores.csv",
            "codigo,comuna,cut_comuna,anio,valor,territorio_distinto\n"
            "ITER010,Iquique,01101,2023,31,false\n"
            "ITER010,Iquique,01101,2024,41,false\n"
            f"MAEPR,Iquique,01101,2024,{binario},false\n",
        )
        zipfile.writestr(
            "datapackage.json", json.dumps({"version": "2026-12-02", "licenses": []})
        )
        zipfile.writestr("LEEME.md", "Solo se incluyen celdas con dato.")
        zipfile.writestr("LICENCIA.txt", "CC BY-NC 4.0")

    fichas = cargar_clasificaciones()
    registro = {
        "version": 1,
        "variables": {
            k: fichas[k]
            for k in (
                "sinim_observatorio:sinim_base_iter010",
                "sinim_observatorio:sinim_base_maepr",
            )
        },
        "datos_comunales": {},
    }

    ruta = tmp_path / "registro.json"
    ruta.write_text(json.dumps(registro), encoding="utf-8")

    llamadas: list[tuple[str, str]] = []

    def descargar(url: str, nombre: str, configuracion: ConfiguracionFuente) -> Path:
        """Entregar el paquete de prueba y comprobar la URL solicitada por el recolector."""
        llamadas.append((url, nombre))
        return archivo

    monkeypatch.setattr(sinim, "descargar_archivo", descargar)

    configuracion = ConfiguracionFuente(
        directorio_salida=tmp_path / "salida",
        directorio_cache=tmp_path / "cache",
        archivo_clasificacion=ruta,
    )

    if binario == "2":
        with pytest.raises(ValueError, match="Codificación binaria desconocida"):
            sinim.recolectar_sinim_observatorio(configuracion, URL)

        return

    resultado = sinim.recolectar_sinim_observatorio(configuracion, URL)

    tabla = pd.read_csv(resultado, dtype=str)
    metadatos = json.loads(resultado.with_suffix(".metadatos.json").read_text("utf-8"))

    assert llamadas == [(URL, "sinim.zip")]

    assert set(zip(tabla["Nombre base"], tabla["Descripción base"], strict=True)) == {
        ("Recepción definitiva", "Proporción de roles"),
        ("Plan regulador", "Existencia del plan"),
    }
    assert set(tabla["Periodo"]) == {"2023", "2024"}
    assert set(tabla["Código CUT"]) == {"01101"}
    assert tabla.loc[tabla["ID Indicador"].eq("sinim_base_maepr"), "Valor"].iloc[
        0
    ] == str(float(binario))

    assert metadatos["version"] == "2026-12-02"
    assert metadatos["archivo_paquete"] == "sinim.zip"
    assert metadatos["url_paquete"] == URL


def test_identificador_sinim_conserva_el_codigo_normalizado() -> None:
    """Normalizar el código municipal independientemente del valor presupuestario."""
    assert _identificador("IADM 125") == "sinim_base_iadm_125"
