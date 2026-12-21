# Índice de Competitividad Comunal (ICC)

El ICC combina indicadores externos y resultados de encuestas para analizar la competitividad de unidades territoriales. Este proyecto permite preparar y normalizar los datos, revisar redundancias, calcular índices por categoría y subsistema, obtener un índice global y evaluar la estabilidad de los resultados.

## Instalación

Se requiere Python 3.13 o superior y [uv](https://docs.astral.sh/uv/). Desde la raíz del repositorio:

```powershell
uv sync
```

Ejecuta el código con el Python del entorno `.venv`. 

Si aún no se disponen de los datos para `analisis_2024_icc.ipynb`, ejecuta `uv run python recoleccion_datos 2024` para generarlos en `data/extracciones/2024/`. La [guía de recolección](recoleccion_datos/README.md) describe las fuentes y los archivos que se generan.

## Pruebas

Desde la raíz del repositorio, `uv run pytest` ejecuta las pruebas sin descargar datos.

Para incluir las descargas reales de 2024, 2025 y 2026, usa `uv run pytest --descargas-reales`. Estas pruebas guardan los datos en directorios temporales y dependen de la disponibilidad de las fuentes públicas.

## Calcular el ICC

Desde la raíz del repositorio, en Python o en una celda de notebook:

```python
from pathlib import Path

from src import ICC

# Directorio donde están los datos
datos = Path("data/datos_2016")

# Instanciar una clase ICC para ejecutar el análisis
icc = ICC(
    datos_externos=datos / "externos_icc_original.csv",
    datos_encuesta=datos / "encuesta_icc_original.csv",
    preguntas_indices=datos / "preguntas_indices.json",
    datos_comunas=datos / "datos_comunas.json",
)

# Ejecutar el análisis con los valores por defecto
indice_global = icc.calcular()

# Obtener los resultados deseados llamando a atributos del ICC
ranking = icc.indices.ranking
indices_por_subsistema = icc.indices.por_subsistema
indices_por_categoria = icc.indices.por_categoria
```

Para un estudio sin encuesta basta con proporcionar `datos_externos` y `datos_comunas`. Al omitir `datos_encuesta` y `preguntas_indices`, la encuesta y sus metadatos se cargan vacíos. `ConfiguracionIndices` se importa desde `src` para definir las ponderaciones de los índices.

En un estudio nuevo, `calcular()` incluye ambas fuentes, normaliza con los extremos observados, excluye variables constantes o sin observaciones y conserva las demás. Usa pesos uniformes dentro de cada categoría y fuente, entre categorías y entre subsistemas. `alpha=0.5` equilibra ambas fuentes cuando están presentes. Las ausencias se propagan y los datos inválidos se rechazan.

Las decisiones se consultan y modifican mediante la dataclass `HiperparametrosICC`:

```python
from src import HiperparametrosICC

# Creamos una instancia de HiperparametrosICC para definir 
# los parámetros deseados y pasárselos a la clase principal ICC
parametros = HiperparametrosICC(metodo_pesos_indices="pca")
indice_con_pesos_pca = icc.calcular(parametros)

# icc.hiperparametros conserva las decisiones metodológicas 
decisiones = icc.hiperparametros.copiar()
```

## API principal

Con el estudio calculado, `icc.dashboard_comuna("Iquique", graficar=True)` devuelve tres tablas de índices: `indice_global`, `indices_subsistemas` e `indices_categorias`. Incluye también un resumen, variables con sus valores originales y puntajes, atributos comunales y una figura opcional.

```python
dashboard = icc.dashboard_comuna("Iquique", graficar=True)
dashboard["indice_global"]
dashboard["indices_subsistemas"]
dashboard["indices_categorias"]
dashboard["variables"]
dashboard["datos_comunales"]
```

| Llamada | Uso |
| --- | --- |
| `icc.calcular(hiperparametros)` | Ejecutar el pipeline del ICC hasta el índice global, completando las etapas necesarias.
| `icc.recalcular(hiperparametros)` | Repetir las etapas registradas, incluidos análisis parciales. |
| `icc.graficar_mapa()` | Mostrar las comunas por su posición en el ICC en un mapa comunal de Chile, con las comunas sin índice en gris. |
| `icc.matriz.construir_matriz_datos(...)` y `normalizar_matriz(...)` | Preparar las fuentes de datos y llevar sus indicadores a `[0, 100]`. |
| `icc.reduccion.analisis_correlacion(...)` y `analisis_informacion(...)` | Revisar asociaciones antes de decidir exclusiones. |
| `icc.reduccion.seleccion_variables(excluir=...)` | Aplicar las exclusiones elegidas. |
| `icc.pca.construir_pca(...)` | Explorar componentes y obtener ponderaciones alternativas. |
| `icc.clustering.clustering_jerarquico(n_grupos=...)` | Agrupar comunas por semejanza de sus características. |
| `icc.clustering.obtener_numero_grupos(...)` | Comparar cortes por silhouette y obtener una sugerencia y sus puntuaciones. |
| `icc.clustering.graficar_dendrograma()` | Representar el árbol completo con una hoja por comuna y colores por grupo. |
| `icc.clustering.graficar_mapa()` | Mostrar los grupos en un mapa comunal de Chile, con las comunas sin grupo en gris. |
| `icc.indices.calcular(...)` | Calcular los índices por unidad territorial a nivel de categorías, subsistemas e índice global. |
| `icc.robustez.sensibilidad(...)` y `bootstrapping(...)` | Comparar decisiones y evaluar la estabilidad de los índices. |

Los análisis de sensibilidad y bootstrap se ejecutan por separado de `calcular` y `recalcular`. Ambos análisis de robustez evalúan cambios en los índices sin reajustar clustering, mientras que `calcular` y `recalcular` repiten clustering cuando está configurado. Los resultados quedan disponibles en las etapas de `icc`.

## Datos

`ICC` requiere las rutas de `datos_externos` y `datos_comunas`. Las rutas de `datos_encuesta` y `preguntas_indices` son opcionales. Si incluyes respuestas de encuesta en la matriz, debes proporcionar también los metadatos de las preguntas.

| Archivo | Contenido |
| --- | --- |
| `datos_externos (formato CSV)` | Formato largo con `Unidad Territorial`, `Variable`, `Subsistema`, `Valor`, `Sentido` y `Categoría`. `Descripción` y otros metadatos son opcionales. |
| `datos_encuesta (formato CSV)` | Formato largo con `Unidad Territorial`, `Pregunta` y `Valor`. Los valores de encuesta ya agregados se usan sin volver a ponderarlos. |
| `preguntas_indices (formato JSON)` | Metadatos por identificador de pregunta: `Subsistema`, `Sentido`, `Categoría` y, opcionalmente, `Descripción`. |
| `datos_comunas (formato JSON)` | Metadatos territoriales por nombre de unidad. No añade unidades que estén ausentes de los CSV. |

Cada variable tiene una categoría conceptual. Las matrices identifican sus columnas por `(Subsistema, Fuente, Variable, Sentido, Categoría)`. Las descripciones de cada identificador se consultan en `icc.matriz.atributos`.

`Sentido` es `positivo` si un valor alto es mejor y `negativo` en caso contrario. La API no asigna categorías ni sentidos por si sola, si no que deben venir incluidos en los datos.

Las ausencias se conservan como `NaN`. Revisa la cobertura antes de interpretar los índices y elige explícitamente cómo tratar valores inválidos, límites de normalización y datos faltantes. 

## Ejemplo paso a paso

El notebook del [análisis del ICC 2016](analisis_2016_icc.ipynb) muestra cómo cargar y normalizar los datos, diagnosticar redundancias, seleccionar indicadores, ajustar el PCA, calcular los índices y evaluar su robustez. El análisis de clustering jerárquico se desarrolla por separado en `analisis_2024_clustering.ipynb`.
