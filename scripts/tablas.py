"""Presentar las tablas de los notebooks ICC según su contenido y sus ejes."""

from html import escape
from typing import Literal

import pandas as pd
from IPython.core.display import HTML
from IPython.display import display
from pandas.io.formats.style import Styler
from pandas.io.formats.style_render import CSSStyles


def _formatear_texto(valor: object) -> str:
    """Escapar el contenido y permitir desplegar los textos extensos."""
    texto = str(valor)
    completo = escape(texto)
    if len(texto) <= 80:
        return completo

    resumen = escape(texto[:77]) + "…"
    return (
        f'<details class="icc-texto"><summary title="{completo}">{resumen}</summary>'
        f'<div class="icc-completo">{completo}</div></details>'
    )


def _formatear_encabezado(valor: object) -> str:
    """Mostrar una etiqueta completa respetando sus saltos de línea."""
    texto = escape(str(valor))
    return f'<span class="icc-etiqueta" title="{texto}">{texto}</span>'


def _formatear_etiqueta(valor: object) -> str:
    """Permitir desplegar los rótulos de fila extensos."""
    contenido = _formatear_texto(valor)
    if len(str(valor)) > 80:
        return contenido

    return _formatear_encabezado(valor)


def _metadatos_eje(eje: pd.MultiIndex, prefijo: str) -> pd.DataFrame:
    """Relacionar cada posición de un eje multinivel con todos sus metadatos."""
    metadatos = eje.to_frame(index=False, allow_duplicates=True)
    metadatos.columns = [
        nombre if nombre is not None else f"Nivel {i + 1}"
        for i, nombre in enumerate(eje.names)
    ]
    metadatos.index = pd.Index(
        [f"{prefijo}{i + 1:03d}" for i in range(len(eje))], name="Código"
    )
    return metadatos


def _estilos_tabla(modo: str) -> CSSStyles:
    """Definir el ancho, el desplazamiento y la expansión de las celdas."""
    ancho = 340 if modo == "metadatos" else 240
    fondo = "var(--vscode-editor-background, var(--jp-layout-color0, white))"
    propiedades = {
        "": f"border-collapse:separate; border-spacing:0; background:{fondo};",
        "thead": "position:sticky; top:0; z-index:2;",
        "th": f"background-color:{fondo} !important; box-sizing:border-box; text-align:left;",
        "th, td": "padding:6px 10px; vertical-align:top; border-bottom:1px solid #8884;",
        "td": f"min-width:90px; max-width:{ancho}px;",
        "tbody th": "min-width:120px; max-width:160px;",
        ".icc-etiqueta": f"display:block; max-width:{ancho}px; overflow-wrap:anywhere; white-space:pre-wrap;",
        "thead .icc-etiqueta": f"width:max-content; max-width:{ancho}px;",
        ".icc-texto": f"width:{ancho}px; text-align:left;",
        "th .icc-texto": "width:160px;",
        ".icc-texto > summary": "cursor:pointer; max-height:3.2em; overflow:hidden; overflow-wrap:anywhere;",
        ".icc-completo": "max-height:200px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; margin-top:6px;",
    }
    return [
        {"selector": selector, "props": props}
        for selector, props in propiedades.items()
    ]


def _tabla_html(dataframe: pd.DataFrame, modo: str, altura: int) -> str:
    """Construir una tabla desplazable con textos desplegables y un índice fijo."""
    with pd.option_context(
        "styler.render.max_rows",
        None,
        "styler.render.max_columns",
        None,
        "styler.render.max_elements",
        max(1, dataframe.size),
    ):
        estilo = (
            Styler(dataframe, cell_ids=False)
            .format(_formatear_texto)
            .format_index(_formatear_etiqueta, axis="index")
            .format_index(_formatear_encabezado, axis="columns")
            .set_sticky(axis="index", pixel_size=120)
            .set_table_styles(_estilos_tabla(modo), overwrite=False)
        )
        tabla = estilo.to_html(sparse_index=False)

    return (
        f'<div class="icc-tabla" style="max-height:{altura}px; max-width:100%; '
        f'overflow:auto; isolation:isolate;">{tabla}</div>'
    )


def mostrar_dataframe(
    dataframe: pd.DataFrame | None,
    altura: int = 500,
    *,
    modo: Literal["numerico", "metadatos", "multinivel"] = "numerico",
) -> None:
    """
    Mostrar una tabla completa con una presentación adaptada a su contenido.

    Parameters
    ----------
    dataframe : pandas.DataFrame or None
        Tabla que se muestra. None omite la presentación. Los datos se conservan.
    altura : int, default=500
        Altura máxima de cada tabla desplazable, en píxeles.
    modo : {"numerico", "metadatos", "multinivel"}, default="numerico"
        ``numerico`` fija los ejes y muestra completos los encabezados, con un
        ancho de hasta 240 píxeles. ``metadatos`` usa columnas más anchas y
        sustituye el índice compuesto por códigos F001, con sus metadatos
        originales en una tabla desplegable. ``multinivel`` también sustituye
        las columnas compuestas por códigos C001 y añade su correspondencia.
        Los códigos identifican posiciones en esta presentación. Los textos
        extensos de las celdas y los rótulos de fila se despliegan al pulsarlos.
    """
    if dataframe is None:
        return

    if modo not in {"numerico", "metadatos", "multinivel"}:
        raise ValueError("modo debe ser 'numerico', 'metadatos' o 'multinivel'.")

    datos = dataframe
    leyendas: list[tuple[str, pd.DataFrame]] = []
    if modo in {"metadatos", "multinivel"}:
        datos = dataframe.copy()
        if isinstance(datos.index, pd.MultiIndex):
            metadatos = _metadatos_eje(datos.index, "F")
            datos.index = metadatos.index
            leyendas.append(("Metadatos de filas", metadatos))

        if modo == "multinivel" and isinstance(datos.columns, pd.MultiIndex):
            metadatos = _metadatos_eje(datos.columns, "C")
            datos.columns = metadatos.index
            leyendas.append(("Metadatos de columnas", metadatos))

    contenido = _tabla_html(datos, modo, altura)
    for titulo, metadatos in leyendas:
        contenido += (
            '<details style="margin-top:8px;">'
            f'<summary style="cursor:pointer;">{titulo} ({len(metadatos)})</summary>'
            f"{_tabla_html(metadatos, 'metadatos', altura)}</details>"
        )

    display(HTML(contenido))
