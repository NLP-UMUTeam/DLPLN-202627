# Catálogo de Reddit para las prácticas de PLN (2025)

Para las prácticas de la asignatura disponemos de un conjunto de publicaciones y comentarios de Reddit correspondientes al año 2025.

El conjunto contiene aproximadamente:

- **18 millones de publicaciones**.
- **306 millones de comentarios**.
- **492 comunidades (subreddits)**.

Los datos proceden de una recopilación parcial de Reddit. Por tanto, **no todas las comunidades de Reddit están disponibles**.

## 1. Comunidades disponibles

En el archivo adjunto `categories.csv` podéis consultar todas las comunidades disponibles, junto con el número de publicaciones y comentarios encontrados.

A continuación se muestran algunos ejemplos:

| Comunidad | Publicaciones | Elegibles | Hilos con comentarios | Comentarios |
|---|---:|---:|---:|---:|
| r/politics | 177.599 | 56.675 | 162.417 | 10.962.843 |
| r/nba | 109.934 | 41.092 | 91.590 | 8.577.335 |
| r/soccer | 108.591 | 28.733 | 102.832 | 6.344.580 |
| r/worldnews | 95.988 | 22.953 | 58.596 | 6.153.985 |
| r/movies | 87.067 | 19.344 | 47.611 | 4.531.507 |
| r/europe | 87.550 | 16.892 | 52.555 | 4.256.011 |
| r/anime | 153.810 | 15.807 | 147.945 | 2.326.341 |
| r/gaming | 46.845 | 13.953 | 36.636 | 3.693.523 |
| r/ChatGPT | 178.180 | 12.396 | 173.247 | 2.905.255 |
| r/cats | 318.391 | 12.002 | 202.399 | 3.762.494 |
| r/buildapc | 213.609 | 10.758 | 177.858 | 1.629.342 |
| r/Music | 176.431 | 7.446 | 128.920 | 1.892.147 |
| r/LocalLLaMA | 43.539 | 7.049 | 33.598 | 697.409 |
| r/science | 19.508 | 3.837 | 17.660 | 867.160 |
| r/programming | 24.181 | 1.455 | 13.607 | 247.254 |
| r/python | 14.360 | 799 | 11.075 | 84.529 |
| r/MachineLearning | 27.632 | 593 | 20.536 | 87.786 |

## 2. ¿Qué significa cada columna?

- **Publicaciones:** número total de publicaciones encontradas en esa comunidad.
- **Elegibles:** publicaciones con un identificador válido, título o cuerpo de al menos 40 caracteres, un mínimo de 20 comentarios declarados y no marcadas como contenido para adultos.
- **Hilos con comentarios:** publicaciones para las que hemos localizado al menos un comentario en el archivo de comentarios.
- **Comentarios:** número de comentarios asociados a esos hilos, antes de aplicar filtros de calidad.

También se incluyen las fechas de la primera y última publicación disponible en cada comunidad.

**Importante:** los recuentos de comentarios incluyen mensajes que podrían descartarse posteriormente (por ejemplo, comentarios eliminados o demasiado cortos). Por tanto, el número de comentarios finalmente recuperados puede ser inferior.

## 3. ¿Cómo seleccionar las comunidades?

Para crear vuestro corpus, podéis utilizar una o varias comunidades relacionadas con el problema que queráis estudiar.

Por ejemplo:

- **Deportes:** `nba`, `soccer`, `nfl`, `tennis`, `formula1`.
- **Entretenimiento:** `movies`, `anime`, `gaming`, `Music`, `television`.
- **Tecnología e informática:** `ChatGPT`, `buildapc`, `programming`, `python`, `LocalLLaMA`.
- **Noticias y actualidad:** `worldnews`, `news`, `europe`, `politics`.
- **Comunidades y experiencias personales:** `relationship_advice`, `dating_advice`, `Parenting`, `travel`.

Estas categorías son orientativas. Podéis explorar otras combinaciones en el catálogo completo.

## 4. Consideraciones para la extracción

El servicio de extracción permite configurar el número de publicaciones por comunidad, el máximo de comentarios por publicación y el número mínimo de comentarios declarados.

Tened en cuenta que:

1. Una publicación puede indicar que tiene muchos comentarios, pero algunos pueden no estar disponibles en nuestros archivos.
2. El catálogo utiliza un mínimo de 20 comentarios declarados para calcular las publicaciones elegibles. Si utilizáis otro valor en el extractor, el número de publicaciones disponibles puede cambiar.
3. No todas las publicaciones contienen suficiente texto para las tareas de PLN.
4. Si utilizáis el modo rápido (`fast=True`), la selección no constituye una muestra uniforme de todas las publicaciones de la comunidad.
5. Los textos proceden de usuarios reales de una plataforma pública y pueden contener lenguaje ofensivo, información personal u otros contenidos sensibles.

**Recomendación:** consultad primero el catálogo y comprobad la calidad de una pequeña muestra de publicaciones y comentarios antes de construir vuestro corpus definitivo.

## Archivo adjunto
`categories.csv` — Catálogo completo de las comunidades disponibles en el volcado de Reddit de 2025, con estadísticas de publicaciones, hilos y comentarios.
