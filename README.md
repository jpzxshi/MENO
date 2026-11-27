# MENO

[MENO (Memory-Efficient Neural Operator)](https://arxiv.org/abs/2609.27739) is a high-performance PDE neural solver based on the Manifold Function Encoder (MFE).

The previous version (ver1) is archived in [MENO ver1.0/](MENO%20ver1.0/). The instructions below apply to the current version.

## Installation

Use Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
```

## Data

Place the sources in `<dataset>/data/raw_zipped/`.

| Directory | Required sources | Download |
|---|---|---|
| `poisson` | `poisson_data.zip`, containing `data_manifest.json`, `star_raw_data.npz` and `annular_raw_data.npz` | [PKU](https://disk.pku.edu.cn/link/AA268BBEB00A7941F19A449A0F040B5817) |
| `darcy` | `deformed_domain_darcy.zip`; uses `smooth_small_scale` and `smooth_large_scale` | [PKU](https://disk.pku.edu.cn/link/AAB53388BC78DF445ABAB035728A525A0A) |
| `nasa` | `trainingData_NASA-CRM.h5` and `testData_NASA-CRM.h5` | [AASM](https://drive.google.com/drive/folders/1KhoZiEHlZhGI8omMwHrp2mZRKGiSAydO?usp=drive_link) |
| `ahmed` | `run_1` through `run_500`, each containing `boundary_<id>.vtp`, `boundary_cell_area_<id>.npy` and `geo_parameters_<id>.csv` | [Hugging Face](https://huggingface.co/datasets/neashton/ahmedml) |

Expected layout after downloading (ZIP archives can remain compressed):

```text
MENO/
├── poisson/
│   └── data/raw_zipped/
│       └── poisson_data.zip
├── darcy/
│   └── data/raw_zipped/
│       └── deformed_domain_darcy.zip
├── nasa/
│   └── data/raw_zipped/
│       ├── trainingData_NASA-CRM.h5
│       └── testData_NASA-CRM.h5
└── ahmed/
    └── data/raw_zipped/
        ├── run_1/
        │   ├── boundary_1.vtp
        │   ├── boundary_cell_area_1.npy
        │   └── geo_parameters_1.csv
        ├── ...
        └── run_500/
            ├── boundary_500.vtp
            ├── boundary_cell_area_500.npy
            └── geo_parameters_500.csv
```

## Training

Run an experiment from the repository root:

```bash
python poisson/main.py
python darcy/main.py
python nasa/main.py
python ahmed/main.py
```

Edit `data_config`, `model_config` and `train_config` in each experiment's `main.py`. Data preparation runs automatically before training.
