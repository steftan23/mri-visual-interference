# MRI Visual Interference

## Overview

A Python-based investigation into how superimposing line glyphs of different widths and angular orientations onto selected MRI image patches influences local Gabor energy responses.

The project uses Gabor filtering and contrast-to-noise ratio (CNR) to investigate the potential visual interference introduced by line glyphs.

## Features

- Load MRI data from NIfTI files using NiBabel.
- Extract selected 2D image patches from a chosen slice of the ground truth.
- Calculate and visualise the 2D Fourier transforms of the selected patches.
- Superimpose line glyphs of different widths and angular orientations onto image patches.
- Apply Gabor filters at a fixed spatial frequency of 0.2 cycles per pixel and angular orientation that is perpendicular to that of the glyph.
- Calculate changes in local Gabor energy following glyph superimposition.
- Quantify changes in Gabor energy using contrast-to-noise ratio (CNR).
- Generate plots of CNR against glyph orientation and glyph width for each image patch.

## Softwares

- Python
- NumPy
- Matplotlib
- NiBabel
- Pillow
- scikit-image

## Repository contents

- `visual_interference.py`: Main Python implementation.
- `data/`: Contains the BigBrain MRI T1 map input dataset (`BigBrainMR_T1map_800um.nii.gz`).
- `sample_plots/`: Contains the generated visualisations:
  - `fourier_transforms.png`: Original image patches and their Fourier transforms.
  - `CNR_against_orientation.webp`: CNR against angular orientation of line glyph.
  - `CNR_against_width.webp`: CNR against width of line glyph.
  - `patch_1_heatmap.png`, `patch_2_heatmap.png`, `patch_3_heatmap.png`: Heatmaps displaying CNR values obtained for each patch
- `requirements.txt`: Python dependencies.

## Installation

Clone the repository:

```bash
git clone https://github.com/steftan23/mri-visual-interference.git
cd mri-visual-interference
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the Python script:

```bash
python visual_interference.py
```

The script loads the MRI dataset, extracts the selected image patches, performs Fourier and Gabor analysis, calculates CNR and generates the corresponding visualisations.
