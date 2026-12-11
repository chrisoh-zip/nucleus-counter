# Cell nucleus counter

Find and count nuclei in real microscopy images using OpenCV, NumPy, and
scikit-image. No pretrained model needed. Built for Computer Vision 101.

This project counts nuclei, not whole cells. It is for learning, not diagnosis.

## Setup and run

Use Python 3.12. Run these commands from the project folder:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset.py download
python nuclei.py --single-panel
```

The download command gets the images, annotations, and split lists from the
official source. The viewer runs all five stages on the first validation image.

## Controls

- **1–5:** switch stages.
- **A/D:** previous or next image.
- **S:** save all five views again.
- **Q/Escape:** quit.

Each image saves five PNGs and a `metrics.json` file under
`outputs/<image>/single/`. Colors stay consistent across stage views.
Omit `--single-panel` for side-by-side comparisons, saved under `outputs/<image>/`.

Save images without opening a window:

```sh
python nuclei.py --single-panel --headless
```

Use `--split training`, `--split validation`, or `--split test` to choose a set.
Add `--image <filename>` to choose an image listed in `data/metadata/<split>.txt`.

## Five stages, one program

All stages live in `nuclei.py`:

1. **Prepare (`prepare`):** preserve the image's 16-bit values, adjust brightness,
   and reduce noise. Original-image views use adjusted brightness for display.
2. **Mask (`foreground`):** use Otsu thresholding to separate nuclei from the
   background, remove small specks, and fill small holes.
3. **Centers (`centers`):** measure distance from the background and mark peaks
   as likely nucleus centers, including within touching groups.
4. **Separate (`separate`):** use watershed to grow regions from the markers,
   remove tiny regions, and give each accepted nucleus a color.
5. **Count (`overlay`, `compare`):** count regions, draw outlines and IDs, and
   compare predictions with the manual annotations.

## Dataset and results

[BBBC039v1](https://bbbc.broadinstitute.org/BBBC039) contains 200 fluorescence
images of U2OS nuclei with manual annotations. The data are CC0. Credit:
Caicedo et al. 2018 and the Broad Bioimage Benchmark Collection
(Ljosa et al., Nature Methods, 2012).

Annotations are decoded using the
[official method](https://gist.github.com/jccaicedo/15e811722fca51e3ae90e8b43057f075):
label connected pixels with equal values in the first RGB channel.

Nine parameter combinations were compared on the 50 validation images.
The chosen settings were fixed before evaluating the 50 held-out test images.

| Test measure | Result |
|---|---:|
| Foreground overlap (pixel IoU) | 0.9171 |
| Individual nucleus matching (instance F1) | 0.8165 |
| Mean absolute count error | 6.70 nuclei per image |

These are averages across test images. Instance matches require IoU greater
than 0.5. Full results for all three splits are in `results.json`.

To repeat parameter selection and evaluation:

```sh
python dataset.py tune
python dataset.py evaluate
```

Tuning updates `parameters.json`. Evaluation uses those settings and saves
per-image scores and example views in `outputs/`. Avoid tuning on test results.

Dim nuclei may be missed, touching nuclei may merge, and irregular nuclei may
split. A correct total can hide these errors. In the crowded test example,
190 nuclei were predicted against 202 annotations. IDs can overlap in dense images.

## Files

- `nuclei.py`: the complete pipeline and viewer.
- `dataset.py`: download, tune, and evaluate using the same pipeline.
- `parameters.json`: the selected settings.
- `results.json`: the recorded evaluation.
- `requirements.txt`: package versions.
- `.gitignore`: excludes data, environments, and generated outputs.
