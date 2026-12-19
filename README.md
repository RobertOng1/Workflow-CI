# Workflow-CI — Hotel Reservations Cancellation (MLflow Project CI/CD)

Repository untuk **Kriteria 3 (Advanced)** pada submission Dicoding **Membangun Sistem Machine Learning**.

## Struktur Repositori

```text
Workflow-CI/
├── .gitattributes
├── .gitignore
├── README.md
├── .github/
│   └── workflows/
│       └── ci.yml
├── artifacts/
│   └── latest/                          # Artefak model terbaru (model.pkl via Git LFS)
│       ├── run_metadata.json
│       ├── classification_report.json
│       ├── estimator.html
│       ├── test_confusion_matrix.png
│       ├── roc_curve.png
│       ├── precision_recall_curve.png
│       ├── feature_importance.png
│       └── model/
└── MLProject/
    ├── MLProject
    ├── conda.yaml
    ├── modelling.py
    ├── docker_hub.txt
    └── hotelreservations_preprocessing/
        ├── train.csv
        └── test.csv
```

## Tahapan GitHub Actions CI/CD

Workflow `.github/workflows/ci.yml` berjalan otomatis saat `push` ke `main` (perubahan pada `MLProject/**` atau `.github/workflows/ci.yml`), `pull_request`, maupun manual melalui `workflow_dispatch`:

1. Menyiapkan Python `3.12.7` dan memasang dependensi sesuai `MLProject/conda.yaml`.
2. Menjalankan MLflow Project (`mlflow run MLProject --env-manager=local`) dengan hyperparameter default hasil tuning terbaik Kriteria 2 (`n_estimators=200`, `max_depth=None`, `min_samples_split=5`, `class_weight="balanced"`).
3. Mengambil `RUN_ID` secara deterministik dari `run_metadata.json` dan memverifikasi kelengkapan artefak model.
4. Membangun Docker image serving menggunakan `mlflow models build-docker --env-manager=local` (`python:3.12.7-slim`).
5. Melakukan smoke test container (`/ping` dan `POST /invocations` menggunakan 3 baris nyata dari `test.csv`).
6. Menyimpan artefak ke GitHub Actions Artifact dan meng-commit `artifacts/latest/` ke repositori ini dengan **Git LFS** (untuk `artifacts/**/*.pkl`).
7. Login ke Docker Hub menggunakan GitHub Secrets, memberi tag `:latest` dan `:sha-<7>`, lalu push ke `robertong/hotel-reservations-model`.

## GitHub Secrets yang Diperlukan

Atur melalui **Settings → Secrets and variables → Actions**:

- `DOCKER_HUB_USERNAME` — username akun Docker Hub
- `DOCKER_HUB_ACCESS_TOKEN` — access token Docker Hub dengan izin **Read & Write**

## Docker Hub

- Repository: https://hub.docker.com/r/robertong/hotel-reservations-model
- Pull & run untuk serving lokal:

```bash
docker pull robertong/hotel-reservations-model:latest
docker run --rm -p 5005:8080 robertong/hotel-reservations-model:latest
curl http://127.0.0.1:5005/ping
```

## Reproduksi Lokal

```bash
mlflow run MLProject --env-manager=local
```
