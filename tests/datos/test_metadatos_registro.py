"""Comprobar la unión de metadatos y su publicación junto con el estudio anual."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pytest

from recoleccion_datos import recoleccion
from recoleccion_datos.infraestructura.observaciones import (
    ConfiguracionFuente,
    Observacion,
    guardar_observaciones,
)


def _registro_prueba(tmp_path: Path, caso: str) -> Path:
    """Preparar decisiones con textos revisados o pendientes de completar."""
    ficha = {
        "Nombre": "Nombre revisado" if caso == "preservar" else None,
        "Descripción": "Definición revisada" if caso == "preservar" else None,
        "Subsistema": "Sociedad",
        "Categoría": "Movilidad Social",
        "Sentido": "positivo",
        "En estudio 2016": False,
    }
    registro = {
        "version": 1,
        "variables": {"observatorio_publico:prueba": ficha},
        "datos_comunales": {},
    }

    ruta = tmp_path / "clasificacion.json"
    ruta.write_text(json.dumps(registro), encoding="utf-8")
    return ruta


def _recolectar(configuracion: ConfiguracionFuente, caso: str, ruta: str) -> Path:
    """Producir metadatos de la fuente y simular una edición concurrente cuando corresponde."""
    if caso == "concurrente":
        archivo = Path(ruta)
        registro = json.loads(archivo.read_text("utf-8"))

        registro["variables"]["observatorio_publico:prueba"][
            "Comentarios de clasificación"
        ] = "Edición concurrente"
        archivo.write_text(json.dumps(registro), encoding="utf-8")

    return guardar_observaciones(
        [
            Observacion(
                territorio="Iquique",
                codigo="01101",
                variable="Nombre publicado",
                descripcion=None
                if caso == "sin_descripcion"
                else "Definición publicada",
                valor=25,
                año=2023 if caso == "completar" else 2024,
                periodo="2023" if caso == "completar" else "2024",
                identificador="prueba",
                unidad="%",
                fuente="Simulada",
                url="https://example.org",
            )
        ],
        configuracion,
        conjunto="observatorio_publico",
    )


@pytest.mark.parametrize(
    "caso",
    ["completar", "preservar", "sin_descripcion", "fallo_publicacion", "concurrente"],
)
def test_publicacion_completa_metadatos_o_conserva_el_estado(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caso: str
) -> None:
    """Completar solo textos faltantes y restaurar resultados si falla la publicación."""
    clave = "observatorio_publico:prueba"
    ruta = _registro_prueba(tmp_path, caso)
    original = ruta.read_bytes()

    destino = tmp_path / "data/extracciones/2024"
    destino.mkdir(parents=True)
    (destino / "anterior.txt").write_text("Estudio anterior", encoding="utf-8")

    monkeypatch.setattr(recoleccion, "RAIZ", tmp_path)
    monkeypatch.setattr(recoleccion, "ARCHIVO_CLASIFICACION", ruta)

    monkeypatch.setattr(
        recoleccion,
        "recolectores",
        lambda año: {
            "observatorio_publico": partial(_recolectar, caso=caso, ruta=str(ruta))
        },
    )

    reemplazar = Path.replace

    def publicar(origen: Path, objetivo: str | Path) -> Path:
        """Simular un fallo al guardar los textos después de mover la extracción."""
        if (
            caso == "fallo_publicacion"
            and origen.name == "clasificacion_actualizada.json"
        ):
            raise OSError("Fallo al publicar los metadatos.")

        return reemplazar(origen, objetivo)

    monkeypatch.setattr(Path, "replace", publicar)

    errores: dict[str, type[Exception]] = {
        "sin_descripcion": ValueError,
        "fallo_publicacion": OSError,
        "concurrente": RuntimeError,
    }

    if caso in errores:
        with pytest.raises(errores[caso]):
            recoleccion.recolectar_datos(2024)

        assert (destino / "anterior.txt").read_text("utf-8") == "Estudio anterior"
        assert ruta.read_bytes() == original or caso == "concurrente"
    else:
        matriz = recoleccion.recolectar_datos(2024)

        actualizada = json.loads(ruta.read_text("utf-8"))["variables"][clave]
        salida = json.loads(matriz.with_name("configuracion.json").read_text("utf-8"))

        assert actualizada["Nombre"] == (
            "Nombre revisado" if caso == "preservar" else "Nombre publicado"
        )
        assert actualizada["Descripción"] == (
            "Definición revisada" if caso == "preservar" else "Definición publicada"
        )
        assert (
            salida["clasificacion"]["variables"][clave]["Descripción"]
            == actualizada["Descripción"]
        )

        assert salida["observaciones"] == (0 if caso == "completar" else 1)

    if caso == "concurrente":
        assert (
            json.loads(ruta.read_text("utf-8"))["variables"][clave][
                "Comentarios de clasificación"
            ]
            == "Edición concurrente"
        )

    assert not (destino.parent / "recoleccion_2024_temp").exists()
