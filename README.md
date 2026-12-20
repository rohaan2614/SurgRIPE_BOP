# SurgRIPE to BOP converter

This script converts a downloaded SurgRIPE release into a BOP-style dataset
that can be used with SurfSurg6D. Point it at the SurgRIPE directory that
contains the LND and MFB split folders; it discovers the available splits and
converts them into a single dataset.

## Requirements

Python 3.8 or newer and these packages:

```bash
python -m pip install numpy scipy opencv-python trimesh PyYAML
```

## Usage

Run the script directly:

```bash
python convert_surgripe.py /path/to/SurgRIPE
```

For example:

```bash
python convert_surgripe.py /shared/rc/blind-robo-doc/datasets/SurgRIPE
```

By default, outputs are written relative to the current working directory:

```text
data/
├── bop/surgripe/                     # BOP dataset
├── detection_results/surgripe/       # test boxes for SurfSurg6D inference
├── surface_samples/surgripe/         # sampled model surface points
└── surface_samples_normals/surgripe/ # corresponding point normals
```

Options:

```text
--data-root PATH          Output data directory (default: ./data)
--dataset-name NAME       Dataset folder name (default: surgripe)
--n-surface-samples N     Samples per object (default: 50000)
--no-surface-samples      Skip point and normal files
--no-test-detections      Skip test boxes derived from masks
```

For example, to write a separate conversion:

```bash
python convert_surgripe.py /path/to/SurgRIPE \
  --data-root /path/to/output --dataset-name surgripe_v1
```

The converter refuses to overwrite a non-empty output dataset or existing
sample/detection outputs. Choose a new `--dataset-name` or move the previous
output before converting again.

## Converted layout

LND and MFB are stored as objects `1` and `2` in one BOP dataset:

| Split | Scene | SurgRIPE subset | Object ID |
|---|---:|---|---:|
| `train` | `000001` | LND training | 1 |
| `train` | `000002` | MFB training | 2 |
| `test` | `000001` | LND test, unoccluded | 1 |
| `test` | `000002` | LND test, occluded | 1 |
| `test` | `000003` | MFB test, unoccluded | 2 |
| `test` | `000004` | MFB test, occluded | 2 |

The downloaded release may have used both `MFB_*` and `MBF_*` spellings. The
converter recognizes either spelling. Missing splits are skipped, but at least
one training split is required. Each input split must contain `image/`,
`mask/`, `pose/`, `joint.stl`, and `config.yaml`. Image, mask, and pose files
must have matching numeric filename stems.

For each instrument, the converter writes `models/obj_XXXXXX.ply` and
`models/models_info.json`. It creates BOP scene camera, pose, and visible-mask
files, and rasterizes each posed mesh to estimate its full silhouette and
visibility metadata. RGB images are copied into the output dataset. Meshes,
poses, camera intrinsics, and translations must already use compatible
coordinate frames and units. The converter does not rescale them; SurfSurg6D
and BOP pose evaluation expect millimeters.

Both instrument entries include the declared discrete symmetry: a 180-degree
rotation around the model-frame y-axis through the origin. Remove or edit this
metadata if that is not a valid symmetry for the meshes being converted.

## Test detections

By default, the converter creates SurfSurg6D detection arrays from the test
masks. Each box tightly encloses a supplied ground-truth visible mask. These
boxes allow pose estimation to be evaluated with oracle object localization;
they do **not** measure the performance of an object detector. For evaluation
with a real detector, replace the generated arrays with that detector's boxes,
object IDs, scene IDs, and view IDs, or pass `--no-test-detections` and provide
those arrays separately.

The arrays are saved as `bboxes.npy` (`[x_min, y_min, x_max, y_max]`),
`obj_ids.npy`, `scene_ids.npy`, and `view_ids.npy` under
`data/detection_results/<dataset-name>/`.

## Training with SurfSurg6D

From the SurfSurg6D repository root, after converting with the default dataset
name:

```bash
CUDA_VISIBLE_DEVICES=0 python -m surfsurg6d.scripts.train_blend surgripe \
  --real --no-synth --n-valid 100 --batch-size 20 --num-workers 4 --max-epochs 200
```

Reduce `--n-valid` if fewer than that many training instances remain after the
trainer's visibility and mask-size filters. Check the SurfSurg6D repository
guide for environment setup, checkpoint locations, and inference instructions.

