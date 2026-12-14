# Reproduction guide

Use Python 3.10 or newer (recommended 3.11) and install dependencies with `python -m pip install -r requirements.txt`. Exact historical package versions have not been verified. Use compatible PyTorch and torchvision builds.

The following commands are templates; replace uppercase placeholders with authorized local paths. Keep experimental data outside the repository. Use fresh output directories where required.

## CuSb workflow

1. Obtain the original QC and training manifests and cropped SEM_CNN_ready directory. The scripts validate the existing QC selection; generation of the manifests is not included.
2. Extract frozen ImageNet ResNet18 features:
   `python extract_sem_features.py --manifest TRAINING_CSV --qc-manifest QC_CSV --image-root SEM_CNN_READY --output DATASET`
3. Extract conventional descriptors:
   `python extract_traditional_sem_features.py --manifest TRAINING_CSV --qc-manifest QC_CSV --resnet-image-features DATASET/SEM_ResNet18_image_features.csv --image-root SEM_CNN_READY --output DATASET`
4. Extract candidate electrochemical labels:
   `python extract_lithiation_labels.py --dataset DATASET --output DATASET`
   Supply repeated --archive arguments if required by the original input layout. Review candidate labels before physical interpretation.
5. Run sample-level regression and sensitivity analysis:
   `python CuSb_sensitivity_analysis/analyze_cusb_sensitivity.py --dataset DATASET --output NEW_OUTPUT`

The dataset directory must include battery_master_metadata_v3.csv, standardized electrochemical traces, candidate labels, and all-magnification CNN and handcrafted feature CSVs. The recovered sensitivity script uses raw deposition duration; the separate historical final comparison script has not been recovered.

## NiG workflow

`python NiG_phase13/reproduce_nig_regression.py --source ARCHIVE_DIRECTORY --metadata METADATA_CSV --notebook ORIGINAL_NOTEBOOK --weights OFFICIAL_RESNET18_CHECKPOINT --output NEW_OUTPUT`

The original notebook is required for historical plating labels. The archive directory must contain NiG_SEM_standardized.zip, NiG_lithiation_standardized.zip, Ni_G_lithiation_csv.zip, and Ni-G SEM.zip. Preserve the sibling handcrafted feature script. NiG uses a different CNN image preprocessing pipeline from CuSb.

## CNN visualization

`python CNN_layer_visualizations/visualize_resnet18_layers.py --feature-script extract_sem_features.py --manifest TRAINING_CSV --qc-manifest QC_CSV --image-root SEM_CNN_READY --raw-root RAW_SEM_ROOT --weights OFFICIAL_RESNET18_CHECKPOINT --reference-features DATASET/SEM_ResNet18_image_features.csv --output NEW_OUTPUT`

Use the official ImageNet ResNet18 V1 checkpoint (hash prefix f37072fd). Do not commit weights or experimental data.

## Verification and limitations

All seven recovered Python scripts passed static syntax parsing. The full pipeline was not rerun during repository preparation. Historical notebook, raw data, manifests and original final CuSb comparison are not supplied. Sample removal analyses are retrospective sensitivity checks, not independent validation. No external test cohort is established.
