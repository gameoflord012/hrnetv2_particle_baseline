# Training

CascadePSP training now uses paired FSS exports from this repository:

```text
images/fss_export/<class>/<image_id>.jpg
images/fss_export/<class>/<image_id>.png
runs/hrnetw32_gpu320/fss_export/<class>/<image_id>.png
```

The image and target mask come from the COCO ground-truth export. The initial
segmentation comes from the HRNet prediction export. Class folders and mask
filenames must match between the two roots; the dataset validates these pairs
before training.

Run from `CascadePSP/` and provide an experiment ID:

```powershell
python train.py coco_refinement --ground-truth ..\images\fss_export --segment ..\runs\hrnetw32_gpu320\fss_export
```

`--ground-truth` and `--segment` default to those paths. The dataset applies the
same random crop and horizontal flip to the image, initial segmentation and
ground-truth mask, with color augmentation on the image only.
The default `--workers 0` avoids Windows multiprocessing spawn issues; increase
it only if needed.

Other hyperparameters remain configurable from the command line; see
[hyper_para.py](../util/hyper_para.py).

## Outputs

For an experiment named `coco_refinement`, TensorBoard logs and checkpoints are
saved under:

```text
../runs/cascadePSP/coco_refinement_<timestamp>/log/
../runs/cascadePSP/coco_refinement_<timestamp>/weights/
```

Checkpoints are saved every 5,000 iterations and once at the end of training.
