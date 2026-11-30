# Bocetos de dibujantes y listas de identidad y pose

Datos propios de la tesis «Beyond Category Matching: Sketch-Based Video Frame Retrieval» (Universidad de Chile, 2026).
Licencia CC BY-NC 4.0 (ver `LICENCIA.txt`).

## bocetos/

387 bocetos PNG hechos por personas mirando el recorte de un objeto en un frame de video, en la app de la tesis.
Cada dibujante tiene un código anónimo (`D01`, `D02`, …), el mismo en todas las colecciones; los códigos `D01` a `D11`
son los del manuscrito. No van nombres, iniciales, fechas, tiempos, trazos ni descripciones. Los PNG se reescribieron sin
bloques auxiliares de metadatos (los píxeles no cambian). Los recortes de referencia no se incluyen.

| colección | bocetos | clases | dibujantes | origen del recorte |
|---|---|---|---|---|
| `piloto` | 229 | 10 | 15 | segundo video controlado (Capítulo 5) |
| `bbc` | 11 | 10 | 4 | notas de BBC |
| `vidvrd` | 147 | 27 | 11 | ImageNet-VidVRD; 140 son los bocetos de la evaluación principal (`en_uso_e1 = 1`) |

`bocetos.csv`: `archivo`, `clase`, `coleccion`, `dibujante`, `objeto` (identificador del recorte:
`<clase>__<fuente>__t<n>`, que puede llevar un sufijo de variante, como `__2`; en `vidvrd` enlaza con `objeto_dibujado` de las
listas usando el identificador completo) y `en_uso_e1` (solo en `vidvrd`: 1 si
el boceto entra en la evaluación principal; 0 si el autor lo excluyó por estar incompleto).

## listas/

Etiquetas de la tarea principal en ImageNet-VidVRD. «frame» es el índice del frame en el video de ImageNet-VidVRD
(desde 0), el mismo de `trajectories` en su anotación; `video` y `tid` son los de esa anotación.

- `identidad.csv` (14.070 pares objeto dibujado × objeto de su categoría): `etiqueta` es `mismo` (491),
  `modelo_otro_color` (15), `dudoso` (1.875) o `distinto` (11.689); `base`
  dice, en los `mismo`, si se decidió por apariencia, individuo o modelo.
- `pose_dibujados.csv` (20.385 filas): nivel de pose (`misma`, `parecida`, `otra`, `sin_nivel`) de cada frame del
  tramo anotado de los 135 objetos dibujados con caja del objeto, respecto del frame dibujado (`frame_dibujado = 1`).
  `en_pagina = 1` marca los frames marcados directamente, en una grilla que une 5 y 2 frames por segundo. Los demás toman el
  nivel del frame marcado más cercano si está a 0,1 s o menos (en empate, el anterior); si no, el de los dos marcados que los
  rodean, si coinciden y el objeto aparece en todos los frames intermedios; en otro caso quedan `sin_nivel`.
- `pose_iguales.csv` (66.390 filas): lo mismo para los 506 pares entre un objeto dibujado y un objeto que cuenta como
  el mismo o como el mismo modelo con otros colores (329 objetos distintos: un mismo objeto puede tener nivel de pose respecto
  de varios dibujos); `muestreado = 1` marca los frames marcados directamente (grilla de 5 frames por segundo en el video del
  dibujo y de 2 en otro video), y los demás reciben el nivel con la misma regla.

Fuentes (archivos usados por la tesis, por su SHA-256): `pose_tiempo_v4d_20261105.json` 4de5aebe8433e058…, `mismo_objeto_v3_pares_completos_20261105.json` a0acf15c129613be…, `pose_iguales_tiempo_v2_20261105.json` dce26f759a5349f9….

## Verificación

`sha256sum -c SHA256SUMS` desde esta carpeta.
