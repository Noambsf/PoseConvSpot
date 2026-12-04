# PoseConvSpot

Official PyTorch implementation of **PoseConvSpot: Overcoming Domain Shifts in Precise Event Spotting for Sports Videos via Pose-Only Spatio-Temporal Regression** (ACM MMSports '26).

[Paper](https://doi.org/10.1145/3841455.3841529) | [Project Page](https://noambsf.github.io/PoseConvSpot)

For qualitative visualizations, ablation studies, and full benchmark results, please refer to the [project page](https://noambsf.github.io/PoseConvSpot).

## Installation

```bash
# Clone the repository
git clone [https://github.com/noambsf/PoseConvSpot.git](https://github.com/noambsf/PoseConvSpot.git)
cd PoseConvSpot

# Create and activate a virtual environment (Conda can also be used)
python3 -m venv env_pcspot
source env_pcspot/bin/activate

# Install PyTorch matching your CUDA version !
pip install torch

# Install remaining dependencies
pip install -r requirements.txt
```

## Data and Checkpoints

Pre-extracted 2D poses for the SportsJumpMotion dataset and pre-trained model weights are hosted on [GitHub Releases](https://github.com/noambsf/PoseConvSpot/releases).

Note: Raw RGB videos from SportsJumpMotion are not redistributed due to licensing restrictions. They are not required to train or evaluate PoseConvSpot, as all pre-extracted poses are provided. If you need the original videos, please refer to the [SportsJumpMotion repository](https://github.com/yinmayoo/Jump-Aware).

### Download and Setup

```bash
# Download and extract pre-extracted 2D poses
mkdir -p SportsJumpMotion
wget [https://github.com/noambsf/PoseConvSpot/releases/download/v1.0.0/SJM_joints.zip](https://github.com/Noambsf/PoseConvSpot/releases/download/v1.0.0/SJM_joints.zip)
unzip SJM_joints.zip -d SportsJumpMotion/

# Download and extract pre-trained checkpoints
mkdir -p ckpts
wget [https://github.com/noambsf/PoseConvSpot/releases/download/v1.0.0/checkpoints_limbkpts.zip](https://github.com/noambsf/PoseConvSpot/releases/download/v1.0.0/checkpoints_limbkpts.zip)
unzip checkpoints_limbkpts.zip -d ckpts/
```

### Dataset Structure

Once extracted, the `SportsJumpMotion/` directory should follow this layout:

```text
SportsJumpMotion/
├── train/
│   └── joints_wham/
│       ├── Basketball/
│       └── Volleyball/
├── validation/
│   └── joints_wham/
│       ├── Basketball/
│       └── Volleyball/
└── test/
    └── joints_wham/
        ├── Basketball/
        └── Volleyball/
```

### Input Pose Format (`.pkl`)

This repository does not include a pose estimation or tracking pipeline. In our experiments, 2D player poses and track IDs were extracted offline using [WHAM](https://github.com/yohanshin/WHAM).

Each video must be represented as a single `.pkl` file containing a Python dictionary with the following structure:

```python
{
    0: {                                    # Frame index (0-based integer)
        1: np.ndarray(shape=(17, 2)),       # player_id (int) -> COCO 17 keypoints (x, y) in pixels
        2: np.ndarray(shape=(17, 2)),
        ...
    },
    1: { ... },                             # Empty dict {} if no player is detected in the frame
    ...,
    "img_shape": (H, W),                    # Video frame resolution
    "fps": 30.0                             # Video frame rate
}
```

## Inference / Demo

To run inference on a single video, only the player poses in the `.pkl` format described above are required. To also generate an annotated visualization video, the corresponding RGB video must be provided.

A basketball example is included in the `demo/` directory. Make sure the paths in `scripts/infer.sh` match your local setup, then run:

```bash
sh scripts/infer.sh
```

## Evaluation

Update the dataset, annotation, and checkpoint paths in `scripts/test_reg.sh`, then run:

```bash
sh scripts/test_reg.sh
```

## Training

Update the paths and hyperparameters (e.g., split, seed, modality) in `scripts/train_reg.sh`, then run:

```bash
sh scripts/train_reg.sh
```

## Training on a Custom Dataset

To train PoseConvSpot on your own dataset (including non-sports domains), adapt the `PoseDatasetRegression` class in `pose_dataset.py`, specifically the annotation loading pipeline so it matches your JSON event annotation format.

## Citation

If you use this code or data in your research, please cite:

```bibtex
@inproceedings{boussouf2026poseconvspot,
  author    = {Boussouf, No{\^a}m and Maglo, Adrien and Chaouch, Mohamed and Pham Dang, Paul and Saito, Hideo},
  title     = {PoseConvSpot: Overcoming Domain Shifts in Precise Event Spotting for Sports Videos via Pose-Only Spatio-Temporal Regression},
  booktitle = {Proceedings of the 9th International Workshop on Multimedia Content Analysis in Sports (MMSports '26)},
  year      = {2026},
  pages     = {1--9},
  publisher = {ACM},
  doi       = {10.1145/3841455.3841529}
}
```

## Acknowledgements

This codebase is inspired by the unofficial Paddle implementation of [PoseConv3D](https://github.com/txyugood/PaddlePoseC3D) (particularly for heatmap generation), uses pose extractions obtained with [WHAM](https://github.com/yohanshin/WHAM), and evaluates on the [SportsJumpMotion](https://github.com/yinmayoo/Jump-Aware) dataset.