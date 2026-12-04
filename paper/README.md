# Manuscript

The maintained manuscript is `main.tex`, with `references.bib` and the final
figures in `figures/`. The source was copied from the author's current paper
directory on 2026-12-04; the original working directory was left intact.

The document uses the Elsevier `elsarticle` class and the `svg` package.
Compile in a TeX Live environment with Inkscape and SVG conversion enabled,
or upload this directory as an Overleaf project. The local class/style files
retain their original notices in `TEMPLATE_LICENSE.txt`.

`experiments/` contains the numerical records behind the paper tables.
Keep author-supplied spatial and temporal summaries distinct from the
reproducible still-image prediction files in the repository's `results/`.
The separately released YOLO detector images live in
`datasets/camera_tiles_v1/` at the repository root. Source videos and the
matched full-scene frames for the spatial ablation remain outside that release.
The manuscript is a research draft and is not covered by the MIT code license.
