# Sketches by human drawers and identity and pose lists

Original data of the thesis “Beyond Category Matching: Sketch-Based Video Frame Retrieval” (Universidad de Chile, 2026).
License CC BY-NC 4.0 (see `LICENSE.txt`). All drawers authorized the publication of their sketches under this license.

## bocetos/

387 PNG sketches drawn by people looking at the crop of an object in a video frame, in the thesis app.
Each drawer has an anonymous code (`D01`, `D02`, …), the same in all collections; the codes `D01` to `D11`
are the drawers D1 to D11 of the manuscript (`D01` is D1, `D02` is D2, and so on), and the codes from `D12` on do not appear in it. No names, initials, dates, times, strokes or descriptions are included. The PNG files were rewritten
without auxiliary metadata chunks (the pixels do not change). The reference crops are not included.

| collection | sketches | classes | drawers | source of the crop |
|---|---|---|---|---|
| `piloto` | 229 | 10 | 15 | second controlled video (Chapter 5) |
| `bbc` | 11 | 10 | 4 | BBC news stories |
| `vidvrd` | 147 | 27 | 11 | ImageNet-VidVRD; 140 are the sketches of the main evaluation (`en_uso_e1 = 1`) |

`bocetos.csv`: `archivo` (file), `clase` (class), `coleccion` (collection), `dibujante` (drawer), `objeto` (identifier of the crop:
`<class>__<source>__t<n>`, which may carry a variant suffix, such as `__2`; in `vidvrd` it links to `objeto_dibujado` in the
lists through the full identifier) and `en_uso_e1` (only in `vidvrd`: 1 if
the sketch enters the main evaluation; 0 if the author excluded it because it was incomplete).

## listas/

Labels of the main task in ImageNet-VidVRD. “frame” is the index of the frame in the ImageNet-VidVRD video
(from 0), the same as in `trajectories` in its annotation; `video` and `tid` are those of that annotation.

- `identidad.csv` (14,070 pairs of a drawn object × an object of its category): `etiqueta` is `mismo` (same; 491),
  `modelo_otro_color` (same model, another color; 15), `dudoso` (uncertain; 1,875) or `distinto` (different; 11,689); for the
  `mismo` pairs, `base` says whether the decision was based on appearance (`apariencia`), the individual (`individuo`) or the
  model (`modelo`).
- `pose_dibujados.csv` (20,385 rows): pose level (`misma`, `parecida`, `otra`, `sin_nivel`: same, similar, other, no level) of
  each frame of the annotated segment of the 135 drawn objects with an object box, relative to the drawn frame (`frame_dibujado = 1`).
  `en_pagina = 1` flags the frames labeled directly, on a grid that combines 5 and 2 frames per second. The others take the
  level of the nearest labeled frame if it is 0.1 s away or less (on a tie, the earlier one); otherwise, that of the two labeled
  frames around them, if they agree and the object appears in all the frames in between; otherwise they remain `sin_nivel`.
- `pose_iguales.csv` (66,390 rows): the same for the 506 pairs between a drawn object and an object that counts as
  the same one or as the same model in other colors (329 distinct objects: one object can have a pose level relative to
  several drawings); `muestreado = 1` flags the frames labeled directly (a grid of 5 frames per second in the video of the
  drawing and of 2 in another video), and the others receive their level with the same rule.

Sources (files used by the thesis, by their SHA-256): `pose_tiempo_v4d_20261105.json` 4de5aebe8433e058…, `mismo_objeto_v3_pares_completos_20261105.json` a0acf15c129613be…, `pose_iguales_tiempo_v2_20261105.json` dce26f759a5349f9….

## Verification

`sha256sum -c SHA256SUMS` from this folder.
