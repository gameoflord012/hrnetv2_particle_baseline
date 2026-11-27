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
python train.py coco_refinement --seed 42 --split-percent 20 --ground-truth ..\images\fss_export --segment ..\runs\hrnetw32_gpu320\fss_export
```

`--ground-truth` and `--segment` default to those paths. The dataset applies the
same random crop and horizontal flip to the image, initial segmentation and
ground-truth mask, with color augmentation on the image only.
The default `--workers 0` avoids Windows multiprocessing spawn issues; increase
it only if needed.

By default, 20% of the unique image filenames are randomly reserved for
validation (`--split-percent 20 --seed 42`). All class pairs sharing a filename
are assigned to the same set. The split is saved in the run directory as
`split.json` and reused when that run directory is reused.
With the current 64 filenames, this gives 51 training images and 13 validation
images (153 and 39 paired samples, respectively). Since the COCO export uses
the same image IDs as HRNet, the same seed, percentage and ordered ID list
produce the same selected validation IDs.
Training uses random 224x224 crops. Validation uses the original image
dimensions with no augmentation; CascadePSP inputs each full image directly
for each foreground class.

Training loads `pretrained/new_model` by default. Override it with `--load
<path>` to use another model checkpoint. The model weights are restored, while
the optimizer and learning-rate schedule start fresh.

Full-resolution validation runs every 50 training iterations. Early stopping
monitors full-resolution binary IoU and, by default, stops after 10 consecutive
validation report windows without an improvement greater than `--min-delta
0.001`. Set `--patience 0` to disable early stopping. The best validation model
is saved as `weights/model_best`; the final model is also saved separately.

Fine-tuning keeps `feats.conv1`, `layer3`, `layer4`, PSP, refinement and output
heads trainable. It freezes `feats.bn1`, `layer1` and `layer2`; their batch
normalization layers stay in evaluation mode during training.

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
The confusion matrix saved after training uses full-resolution predictions from
the best validation check.
The 4-class matrix uses rows for ground truth and columns for predictions in
`Background, Brush, Burr, Cast` order. Independent foreground masks are combined
by choosing the highest class probability when it exceeds 0.5; otherwise the
pixel is assigned to Background. Row-normalized percentages are included too.
