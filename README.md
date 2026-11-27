# Recuperación de frames de video a partir de bocetos

Código de la tesis *Beyond Category Matching: Sketch-Based Video Frame Retrieval*. La tarea principal es encontrar el objeto que dibujó una persona y ordenar los frames por la pose del objeto. El índice agrupa los patches de cada video y puntúa cada frame con los centroides de los grupos que aparecen en él. La evaluación compara ese orden con el de la fuerza bruta sobre patches y el del CLS por frame.

## Probar el cálculo desde un clon limpio

Se usó Python 3.10.12 en Linux. Desde la raíz del repositorio se puede comprobar el cálculo en CPU con vectores generados en memoria.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -c versiones-entorno.txt -r requirements-recuperacion.txt
python evaluacion/p123_comun.py
python -m unittest discover -s metricas -p 'test_metrics.py'
OMP_NUM_THREADS=1 python recuperacion/comprobar.py
```

Para usar solo los evaluadores basta con instalar `requirements.txt`. El ejemplo numérico comprueba el muestreo, las reglas de selección del número de clusters, la fuerza bruta y el reranking. Usar la GPU requiere la distribución de PyTorch correspondiente a la plataforma. Los tiempos publicados corresponden a una TITAN RTX.

## Puntuar un video

El punto de entrada recibe un NPZ con los frames **guardados de un solo video**, en orden. Las matrices son tokens con norma L2 unitaria, de tipo float16 o float32. Para replicar el banco se usan los tokens archivados de skDINO-WS y el mismo orden de consultas.

| Clave | Forma | Contenido |
|---|---|---|
| `cls` | frames × dimensión | Un vector global por frame |
| `patches` | frames × patches × dimensión | Patches en el orden espacial del encoder |
| `consultas` | bocetos × dimensión | Un vector por boceto |
| `banco` | bocetos de calibración × dimensión | Banco prefijado para la regla por fidelidad |

```sh
mkdir -p salidas
python recuperacion/puntuar.py tokens_video.npz salidas/largo.npz --regla largo
python recuperacion/puntuar.py tokens_con_banco.npz salidas/fidelidad.npz --regla fidelidad
```

Cada salida contiene el valor de K y cuatro matrices de puntajes para los mismos frames y bocetos. La regla por largo elige K a partir del número de patches. La regla por fidelidad usa el banco de calibración y el umbral 0,80. En la extracción de la tesis, los candidatos provienen de una grilla de 5 fps, conservan su proporción y se usa el lado corto de 224 píxeles. La función `regla` de `recuperacion/muestreo.py` aplica el umbral de coseno 0,95 y el plazo de 0,5 s sobre los CLS renormalizados. El módulo `reranking.py` reordena el prefijo del CLS con la segunda matriz de puntajes que se le entrega.

### Extraer desde imágenes propias

Con `requirements-extraccion.txt`, el módulo `dinov3_model.py` del laboratorio y el checkpoint WS indicado en las fuentes, se puede partir de imágenes. Preparar un JSON con las rutas en orden, relativas al JSON, y la posición temporal de cada candidato de la grilla de 5 fps. Todas las imágenes de un video deben tener la misma geometría. El ejemplo usa un candidato y un boceto cuadrado. Se puede agregar una lista `banco` con las consultas prefijadas de calibración.

```json
{"frames": [{"segundo": 0.0, "archivo": "fotograma.png"}], "bocetos": ["consulta.png"]}
```

```sh
python recuperacion/extraer.py ejemplo.json salidas/tokens.npz --modelo recursos/dinov3_model.py --pesos recursos/skDinoV3_sketchy.ckpt
python recuperacion/puntuar.py salidas/tokens.npz salidas/resultado.npz
```

La extracción conserva las posiciones de los frames seleccionados. Para CUDA, fijar `CUBLAS_WORKSPACE_CONFIG=:4096:8` antes de iniciar el intérprete. Esta interfaz recibe imágenes ya decodificadas. La reproducción de un contenedor de video requiere también reproducir la grilla y la decodificación originales.

## Reproducir las medidas con el banco autorizado

`TESIS_DATOS` apunta al directorio que contiene `vidvrd_anotado/` y `external/vidvrd/vidvrd-dataset/{train,test}/`. Se necesitan las anotaciones oficiales de trayectorias, `clips_anotados.json`, las etiquetas privadas de identidad y pose y los archivos de la corrida. El módulo `evaluacion/p123_etiquetas.py` especifica los nombres relativos y las huellas del banco. Para la fila de la regla por largo, el subdirectorio de corrida contiene `meta.json`, `puntajes_G_R.npz` y el `p123_G_R.json` publicado. Se debe usar el intérprete sin optimización para conservar los controles con `assert`.

```sh
export TESIS_DATOS="$PWD/datos"
mkdir -p salidas
banco=rehacer_ws_enm8v5_e1e2_L/semilla0
python evaluacion/p123_regla.py --dir "$banco" --regla G_R \
  --metodos centroid-max c2f-rank exact-patch cls-frame approx-max c2f-M3 \
  --salida salidas/p123.json
python evaluacion/contrastar.py salidas/p123.json exact-patch centroid-max \
  --medida P1_objeto_hit10 --split todo
python evaluacion/tramo_propio.py --dir "$banco" --regla G_R --salida salidas/tramo.json
```

La primera salida contiene métricas por partición, sensibilidad, medida, método y clase. Permite evaluar matrices de otros métodos con la misma galería y las mismas consultas mediante `--metodos`. El banco distingue 140 bocetos de dibujantes para el objeto y la pose, y 190 consultas de Sketchy para categoría. Las medidas temporales utilizan rachas y tienen en cuenta las unidades relevantes sin frames guardados. El Hit@10 trata los empates en el corte por su esperanza. El contraste resta en el orden indicado y remuestrea las clases emparejadas.

El evaluador de escala usa como control las **filas originales congeladas** de los 140 bocetos. Además de la fila por largo, lee la referencia del reranking SQ8 de la corrida. El archivo regenerado por la versión portable de `tramo_propio.py` registra una huella de programa distinta. Para contrastar la escala se entrega al evaluador el original por su SHA-256.

```sh
python evaluacion/evaluar_escala_bbc_v2.py --filas-v3 datos/filas_v3.json \
  --salida salidas/bbc_cero.json
python evaluacion/evaluar_escala_bbc_v2.py --filas-v3 datos/filas_v3.json \
  --bbc datos/entrega/bbc.npz --sq8-union-dir datos/entrega \
  --prefijos datos/prefijos_bbc.json --manifiesto datos/entrega/manifiesto_productor.json \
  --tamanos '+1h,+5h,+20h,+60h' --salida salidas/bbc_prefijos.json
```

En escala, un positivo es un frame del video de origen con la caja del objeto dibujado. Se excluyen los frames de ese video sin la caja. Los frames de otros videos, incluidos los de BBC, son negativos por definición de la tarea. La medida de misma pose usa las etiquetas del tramo propio. El ejemplar de `referencia/` conserva los bytes del evaluador BBC congelado. El de `evaluacion/` verifica el módulo de etiquetas portable.

## Comparaciones complementarias

- El productor de texto puntúa el nombre de la clase con SigLIP 2 y CLIP, y lo combina con los puntajes del boceto mediante RRF y combinación convexa. Requiere `requirements-texto.txt`, las revisiones de modelos de `texto/insumos.json` y los globales archivados. La comprobación bit a bit del productor usa el paralelismo del entorno de referencia. Forzar a un hilo las bibliotecas BLAS y OpenMP cambió la huella del archivo de puntajes. Con los insumos dispuestos como indica `texto/enc_texto.py`, ejecutar `python texto/enc_texto.py --salida salidas/texto`.
- `evaluacion/enc_eval.py` y `texto/enc_texto_eval.py` son los conductores de los informes de imagen, video, SBIR y texto. La reproducción íntegra con esos conductores requiere también el árbol histórico de contratos ejecutables X4 v2c y sus registros. Se verifica por huella al leerlo. Para recalcular las medidas desde matrices ya reunidas, usar `p123_regla.py` con el directorio de la corrida y sus métodos, y `contrastar.py`.
- `confirmatorio/elegir_confirmatorio_v2.py` reconstruye la elegibilidad y el reparto. `confirmatorio/potencia_v3b.py` calcula la proyección del diseño v3 en el banco. Los argumentos posicionales de ambos están en su cabecera. La proyección precede al reparto definitivo por elegibilidad. Los resultados del banco no constituyen observaciones del confirmatorio.
- `evaluacion/repro_hibrido_puntajes_claude.py` coteja el reranking exacto por bytes. `evaluacion/kappa_claude.py` calcula acuerdo nominal y ponderado a partir de las anotaciones que le entregue el investigador.

Los bocetos y las etiquetas de personas, los frames, las matrices de puntajes y los pesos se obtienen por sus vías de acceso respectivas. Las pruebas sintéticas se pueden ejecutar sin esos materiales. [Fuentes de los modelos y colecciones](FUENTES.md)
