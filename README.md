# Índice de Competitividad Comunal (ICC)

El ICC combina indicadores externos y resultados de encuestas para analizar la competitividad de unidades territoriales. Este proyecto permite preparar y normalizar los datos, revisar redundancias, calcular índices por categoría y subsistema, obtener un índice global y evaluar la estabilidad de los resultados.

## Instalación

Se requiere Python 3.13 o superior y [uv](https://docs.astral.sh/uv/). Desde la raíz del repositorio:

```powershell
uv sync
```

Ejecuta el código con el Python del entorno `.venv`. 

## Calcular el ICC

Desde la raíz del repositorio, en Python o en una celda de notebook:

```python
from pathlib import Path

from src import ICC

# Directorio donde están los datos
datos = Path("data/")

# Instanciar una clase ICC para ejecutar el análisis
icc = ICC(
    datos_externos=datos / "datos_externos.csv",
    datos_encuesta=datos / "datos_encuesta.csv",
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

| Llamada | Uso |
| --- | --- |
| `icc.calcular(hiperparametros)` | Ejecutar el pipeline del ICC hasta el índice global, completando las etapas necesarias.
| `icc.recalcular(hiperparametros)` | Repetir las etapas registradas, incluidos análisis parciales. |
| `icc.matriz.construir_matriz_datos(...)` y `normalizar_matriz(...)` | Preparar las fuentes de datos y llevar sus indicadores a `[0, 100]`. |
| `icc.reduccion.analisis_correlacion(...)` y `analisis_informacion(...)` | Revisar asociaciones antes de decidir exclusiones. |
| `icc.reduccion.seleccion_variables(excluir=...)` | Aplicar las exclusiones elegidas. |
| `icc.pca.construir_pca(...)` | Explorar componentes y obtener ponderaciones alternativas. |
| `icc.clustering.clustering_jerarquico(n_grupos=...)` | Agrupar comunas por semejanza de sus características. |
| `icc.clustering.obtener_numero_grupos(...)` | Comparar cortes por silhouette y obtener una sugerencia y sus puntuaciones. |
| `icc.clustering.graficar_dendrograma()` | Representar la jerarquía ya calculada. |
| `icc.indices.calcular(...)` | Calcular los índices por unidad territorial a nivel de categorías, subsistemas e índice global. |
| `icc.robustez.sensibilidad(...)` y `bootstrapping(...)` | Comparar decisiones y evaluar la estabilidad de los índices. |

El clustering jerárquico es opcional y no es necesario para calcular índices. Utiliza los indicadores seleccionados o normalizados y añade por defecto los atributos cuantitativos comunales, excluyendo etiquetas y códigos identificadores. Usa `usar_datos_comunas=False` para trabajar solo con los indicadores. 

Los análisis de sensibilidad y bootstrap se ejecutan por separado de `calcular` y `recalcular`. Ambos análisis de robustez evalúan cambios en los índices sin reajustar clustering, mientras que `calcular` y `recalcular` repiten clustering cuando está configurado. Los resultados quedan disponibles en las etapas de `icc`.

## Datos

`ICC` recibe las rutas de cuatro archivos.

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

Para ver un ejemplo de uso del pipeline completo, ver el notebook del [análisis del ICC 2016](analisis_icc_2016.ipynb). El ejemplo recorre la carga, normalización, diagnóstico de redundancias, selección, PCA, clustering jerárquico, construcción de índices y robustez. Explica qué parámetros puedes cambiar, qué resultados revisar y cómo repetir el análisis con `calcular` o `recalcular`.
