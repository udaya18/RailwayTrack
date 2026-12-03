# Railway Track Fault Classification — V2.0 (Dataset Overview & EDA)

This module provides **Dataset Overview** and **Exploratory Data Analysis (EDA)** for the Railway Track Fault Image Classification dataset (`Defective` vs. `Non defective`).

## Structure

```text
RailwayTrack_EDA/
├── dataset_overview.py
├── eda.py
├── requirements.txt
├── README.md
└── results/
    ├── class_distribution.png
    ├── sample_images.png
    ├── image_dimensions.png
    ├── dataset_summary.csv
    ├── dataset_summary.json
    └── eda_report.txt
```

## Installation & Execution (Windows)

```bat
cd /d D:\Project\RailwayTrack_EDA
pip install -r requirements.txt

python dataset_overview.py --dataset-dir D:\Project\RailwayTrack_DeepLearning\dataset
python eda.py --dataset-dir D:\Project\RailwayTrack_DeepLearning\dataset
```
