# Beyond Category Matching: Sketch-Based Video Frame Retrieval

When people recall a scene, whether from real life, a film or a YouTube video, they remember its objects and where they were. A sketch expresses that memory even when the object's name is unknown; a category such as dog, car or phone does not capture the details of that mental image. Code for the thesis *Beyond Category Matching: Sketch-Based Video Frame Retrieval* (Universidad de Chile, 2026), which searches video for the frames that show the object as it was drawn: the same object, seen from the same side and with the same orientation (its pose). It uses the frozen sketch-photo encoder skDINO without training any model.

<p align="center">
  <img src="assets/teaser.gif" width="100%" alt="Query sketch of a watercraft by a human drawer, the matching region of max over clusters in each frame, and the top five frames of CLS per frame and of max over clusters, L">
</p>

<p align="center"><sub>One query of the main task: a watercraft sketch by a human drawer, searched with frozen skDINO-WS in G<sub>R</sub>, a gallery of 16,702 frames sampled from the annotated ImageNet-VidVRD timeline. For max over clusters with the length rule, the highlighted region of each frame is the cluster of patches that gives the frame its score. CLS per frame returns the drawn object in the same or a similar pose (✓) in four of its top five frames. Max over clusters (seed 0) returns five frames of another object of the same class (◐), tied for first place. The marks come from the ground truth. After an initial draw showed no class-only matches, the selection rule was revised. This query was sampled with seed 0 from the 26 of 130 eligible queries for which at least one method returned both marks in the top five under every tie-break. All 26 qualified through CLS per frame alone. The results below cover the full evaluation set.</sub></p>

<p align="center">
  <a href="material_complementario.pdf"><img src="https://img.shields.io/badge/Supplementary_material-PDF-B31B1B" alt="Supplementary material (PDF)"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-0072B2" alt="Code license: MIT"></a>
  <!-- <a href="THESIS.pdf"><img src="https://img.shields.io/badge/Thesis-PDF-B31B1B" alt="Thesis (PDF)"></a> -->
</p>

## Overview

The thesis compares three ways to score each frame against a sketch: against all its patches (brute force), against its global vector (CLS per frame), and against the centroids of a per-video k-means index (max over clusters). The index is built once per video: the frozen skDINO-WS encoder gives one vector per patch, spherical k-means groups all the patches of the video into *K* clusters, with *K* set by a rule, and the index keeps the *K* centroids and the cluster of each patch. At query time the sketch is compared only with the *K* centroids, and the score of each frame comes from those *K* similarities and the cluster of each patch. The length rule (L) chooses *K* from the number of patches; the fidelity rule (B80) uses a bank of calibration sketches and the threshold 0.80. Coarse-to-fine recomputes the exact score on the patches of the candidate clusters.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="Indexing once per video and query with max over clusters">
</p>

<p align="center"><sub>Method with max over clusters. Top: indexing, once per video before the evaluated queries; the B80 rule also uses a fixed bank of calibration sketches. Bottom: the query; the sketch is compared only with the <i>K</i> centroids. The optional threshold is applied to the score and turns it into a presence decision.</sub></p>

## Main results

The annotated segments of 1,000 ImageNet-VidVRD videos form a single timeline spanning 72.9 minutes. The search gallery G<sub>R</sub> contains 16,702 frames sampled from that timeline. Frozen skDINO-WS, length rule (L) for the index, training and test together, seed 0. The main task uses 140 sketches by human drawers of 135 objects; category search, a secondary task, uses 190 Sketchy sketches. No method wins on every measure.

| Method | Object AP | Object Hit@10 | Pose concordance | Category mAP, Sketchy | Search (ms) | Search memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Brute force | 0.338 | **0.648** | 0.811 | 0.439 | 29.67 | 16,049.7 |
| CLS per frame | 0.329 | 0.626 | 0.753 | 0.406 | **1.57** | **49.1** |
| Max over clusters, L | **0.375** | 0.470 | 0.694 | **0.461** | 1.66 | 246.7 |
| Coarse-to-fine, L | 0.321 | **0.648** | **0.815** | 0.402 | 6.15 | 16,339.8 |

<sub>Object AP, object Hit@10 and pose concordance: finding the drawn object and ranking its frames by the drawn pose, with the sketches by human drawers. AP is computed over time, on units, with ties counted as a block; Hit@10 is the probability of at least one relevant frame among the first ten saved frames; pose concordance is measured over time within the object. Category mAP: category search with Sketchy sketches. Pose concordance is defined for 100 of the 140 sketches (98 objects, 25 classes). Search time is measured from the query vector on the GPU to the full ranking on a TITAN RTX, one query at a time. The reported time is the median across 21 sketches drawn by people, each timed five times and summarized by its median. Search memory: the search state each method keeps on the GPU, without the model (326.9 MiB in all). The cost measurement is exploratory and was made after opening the test split. Table 6.2 of the thesis compares six methods under the length rule. For the main task, the exploratory analysis in Table E.12 adds noisy-OR and the raw sum. Bold marks the best observed value in each column among the four methods shown, including ties. The comparisons below use differences computed before rounding.</sub>

- **Object AP.** Max over clusters has 0.036 higher object AP than brute force (95% paired class-bootstrap interval [0.011; 0.062]); all five pairwise intervals for max over clusters minus each alternative lie above zero. The identity labels come from a single annotator, the author. With B80 the interval against brute force includes zero, and with a single index for the whole gallery the AP is lower. The interval against brute force includes zero when ties in the index are broken at random. It excludes zero when frames within one second of the reference frame are removed from its source video.
- **Object Hit@10.** Brute force, tied with coarse-to-fine, obtains 0.178 more than max over clusters, [0.104; 0.259], and is not distinguishable from CLS per frame. A higher object AP does not imply more hits among the first frames. The brute-force advantage over max over clusters has an interval that includes zero when frames within one second of the reference frame are removed from its source video. In the original gallery, random tie-breaking in the index leaves its mean Hit@10 unchanged at the reported precision.
- **Pose concordance.** Coarse-to-fine obtains 0.121 more than max over clusters, [0.067; 0.181], and is not distinguishable from brute force (0.004, [−0.009; 0.014]). The pose labels come from a single annotator; the loss of max over clusters is compatible with the ties between frames of the same cluster.
- **Category search with Sketchy sketches.** Max over clusters obtains 0.022 more than brute force, [0.011; 0.034]; all five pairwise intervals for max over clusters minus each alternative lie above zero. 117 of the 190 sketches belong to the training split of skDINO-WS; in the 5 absent classes the difference from brute force across both evaluation splits is 0.011, and −0.007 on the test split alone.
- **Cost.** CLS per frame uses the least search memory (49.1 MiB) and takes 28.1 ms end to end, from the sketch PNG to the ranking. Max over clusters with the length rule retains 246.7 MiB and takes 28.1 ms; brute force retains 15.67 GiB and takes 56.8 ms. Brute force in float32 fits on one TITAN RTX for the gallery sampled from these 72.9 minutes. In synthetic scaling runs that replicate the gallery, CLS per frame and max over clusters still answer in milliseconds with 60.7 hours of video. A projection from real galleries of several durations (parts of the annotated video, and the video plus 1 to 60 hours of BBC news), in which a straight line with intercept predicted the memory of the three largest galleries better than a line through the origin, a power law or a parabola (median error of 1.8% and 2.2%), estimates that the 23.29 GiB of free memory on that 24 GB GPU would hold CLS per frame for about 7.8 million kept frames, about 570 hours of video like ImageNet-VidVRD's or 860 hours of BBC news, and max over clusters for about 110 and 320 hours. It is a projection, not a measurement, and search time is not projected.

The full evaluation, the other configurations of the index and the scale experiments are in the thesis and in the [supplementary material](material_complementario.pdf).

## Citation

```bibtex
@mastersthesis{albornoz2026beyond,
  author  = {Albornoz Alfaro, Ignacio},
  title   = {Beyond Category Matching: Sketch-Based Video Frame Retrieval},
  school  = {Universidad de Chile},
  address = {Santiago, Chile},
  type    = {Master's thesis},
  year    = {2026}
}
```

## Test the computation from a clean clone

Python 3.10.12 on Linux was used. From the root of the repository, the computation can be checked on the CPU with vectors generated in memory.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -c versiones-entorno.txt -r requirements-recuperacion.txt
python evaluacion/p123_comun.py
python -m unittest discover -s metricas -p 'test_metrics.py'
OMP_NUM_THREADS=1 python recuperacion/comprobar.py
```

To use only the evaluators, installing `requirements.txt` is enough. The numerical example checks the sampling, the rules that select the number of clusters, brute force and the reranking. Using the GPU requires the PyTorch distribution for the platform. The published times correspond to a TITAN RTX.

## Score a video

The entry point receives an NPZ with the **saved frames of a single video**, in order. The matrices are tokens with unit L2 norm, of type float16 or float32. For comparison with the archived runs, use the same skDINO-WS tokens, query order and query batches. Scoring only the saved frames can change rounding and reorder nearly tied frames. Use the archived scores to reproduce the reported metrics.

| Key | Shape | Content |
|---|---|---|
| `cls` | frames × dimension | One global vector per frame |
| `patches` | frames × patches × dimension | Patches in the spatial order of the encoder |
| `consultas` | sketches × dimension | One vector per sketch |
| `banco` | calibration sketches × dimension | Predefined bank for the fidelity rule |
| `grilla` | 2 | Rows and columns of the patch grid of each frame; optional, needed only for noisy-OR (`extraer.py` writes it) |

```sh
mkdir -p salidas
python recuperacion/puntuar.py tokens_video.npz salidas/largo.npz --regla largo
python recuperacion/puntuar.py tokens_con_banco.npz salidas/fidelidad.npz --regla fidelidad
```

Each output contains the value of K and one score matrix per method for the same frames and sketches: `cls-frame`, `exact-patch` (brute force), `centroid-max` (max over clusters), `c2f-rank` (max over clusters with tie-break), `approx-max` (approximate max), `c2f-M3` (coarse-to-fine), `raw-sum` and, when the input has `grilla`, `noisy-or`. The length rule chooses K from the number of patches. The fidelity rule uses the calibration bank and the threshold 0.80. In the extraction of the thesis, the candidates come from a 5 fps grid, keep their aspect ratio and use a short side of 224 pixels. The function `regla` of `recuperacion/muestreo.py` applies the cosine threshold 0.95 and the 0.5 s time limit on the renormalized CLS vectors. The module `reranking.py` reorders the CLS prefix with the second score matrix it is given.

### Extract from your own images

With `requirements-extraccion.txt`, the laboratory's `dinov3_model.py` module and the WS checkpoint listed in the sources, you can start from images. Prepare a JSON with the paths in order, relative to the JSON, and the time position of each candidate of the 5 fps grid. All the images of a video must have the same geometry. The example uses one candidate and a square sketch. A `banco` list with the predefined calibration queries can be added.

```json
{"frames": [{"segundo": 0.0, "archivo": "fotograma.png"}], "bocetos": ["consulta.png"]}
```

```sh
python recuperacion/extraer.py ejemplo.json salidas/tokens.npz --modelo recursos/dinov3_model.py --pesos recursos/skDinoV3_sketchy.ckpt
python recuperacion/puntuar.py salidas/tokens.npz salidas/resultado.npz
```

The extraction keeps the positions of the selected frames. For CUDA, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting the interpreter. This interface receives images that are already decoded. Reproducing a video container also requires reproducing the original grid and decoding.

## Reproduce the measures with the authorized bank

`TESIS_DATOS` points to the directory that contains `vidvrd_anotado/` and `external/vidvrd/vidvrd-dataset/{train,test}/`. The official trajectory annotations, `clips_anotados.json`, the original identity and pose annotation files and the run files are needed. The module `evaluacion/p123_etiquetas.py` specifies the relative names and the fingerprints of the bank. For the row of the length rule, the run subdirectory contains `meta.json`, `puntajes_G_R.npz` and the published `p123_G_R.json`. The interpreter must be used without optimization to keep the `assert` checks.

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

The first output contains metrics by split, sensitivity, measure, method and class. It allows evaluating matrices of other methods with the same gallery and the same queries through `--metodos`. The bank distinguishes 140 sketches by drawers for the object and the pose, and 190 Sketchy queries for category. The temporal measures use runs and take into account the relevant units without saved frames. Hit@10 treats ties at the cutoff by their expectation. The contrast subtracts in the order given and resamples the paired classes.

The scale evaluator uses as control the **original frozen rows** of the 140 sketches. Besides the length row, it reads the reference of the SQ8 reranking of the run. The file regenerated by the portable version of `tramo_propio.py` records a different program fingerprint. To contrast the scale, the original is given to the evaluator by its SHA-256.

```sh
python evaluacion/evaluar_escala_bbc_v2.py --filas-v3 datos/filas_v3.json \
  --salida salidas/bbc_cero.json
python evaluacion/evaluar_escala_bbc_v2.py --filas-v3 datos/filas_v3.json \
  --bbc datos/entrega/bbc.npz --sq8-union-dir datos/entrega \
  --prefijos datos/prefijos_bbc.json --manifiesto datos/entrega/manifiesto_productor.json \
  --tamanos '+1h,+5h,+20h,+60h' --salida salidas/bbc_prefijos.json
```

At scale, a positive is a frame of the source video with the box of the drawn object. Frames of that video without the box are excluded. Frames of other videos, including those of BBC, are negatives by definition of the task. The same-pose measure uses the pose labels for the drawn object in its source segment. The copy in `referencia/` keeps the bytes of the frozen BBC evaluator. The one in `evaluacion/` verifies the portable labels module.

## Complementary comparisons

- The text producer scores the class name with SigLIP 2 and CLIP, and combines it with the sketch scores through RRF and convex combination. It requires `requirements-texto.txt`, the model revisions of `texto/insumos.json` and the archived global vectors. The bit-for-bit check of the producer uses the parallelism of the reference environment. Forcing the BLAS and OpenMP libraries to one thread changed the fingerprint of the score file. With the inputs arranged as `texto/enc_texto.py` indicates, run `python texto/enc_texto.py --salida salidas/texto`.
- `evaluacion/enc_eval.py` and `texto/enc_texto_eval.py` are the drivers of the image, SBIR and text reports. Full reproduction with those drivers also requires the historical tree of executable contracts X4 v2c and their records. It is verified by fingerprint when read. To recompute the measures from matrices already gathered, use `p123_regla.py` with the run directory and its methods, and `contrastar.py`.
- `confirmatorio/elegir_confirmatorio_v2.py` rebuilds the eligibility and the allocation. `confirmatorio/potencia_v3b.py` computes the projection of the v3 design on the bank. The positional arguments of both are in their header. The projection precedes the final allocation by eligibility. The results of the bank are not observations of the confirmatory study.
- `evaluacion/repro_hibrido_puntajes_claude.py` checks the exact reranking byte by byte. `evaluacion/kappa_claude.py` computes nominal and weighted agreement from the annotations the researcher provides.

The released sketches and identity and pose labels are available in [the data directory](datos/README.md) under [CC BY-NC 4.0](datos/LICENSE.txt). The frames, score matrices and model weights have separate access requirements. The synthetic tests can be run without those materials. [Sources of the models and collections](SOURCES.md)
