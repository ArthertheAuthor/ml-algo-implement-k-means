# KMeans Studio

A lightweight full-stack K-Means clustering web app.

## Structure
```
kmeans-app/
├── backend/
│   └── app.py          ← Flask API (port 5050)
├── frontend/
│   └── index.html      ← Open this in your browser
├── start.sh            ← One-command launcher
└── README.md
```

## Setup

### 1. Install dependencies
```bash
pip install flask flask-cors pandas numpy scikit-learn matplotlib openpyxl
```

### 2. Start the backend
```bash
cd backend
python app.py
```
Or run `bash start.sh` from the project root.

### 3. Open the frontend
Open `frontend/index.html` in your browser (just double-click it).

---

## Features
- Upload CSV or Excel (.xlsx/.xls)
- Auto or manual k selection
- Standardization toggle
- Elbow Method plot
- Silhouette Score plot
- Cluster scatter plot (first 2 features)
- Cluster size bar chart
- Centroid table (original scale)
- Data preview with cluster assignments

## API Endpoint
`POST /analyze` — accepts `multipart/form-data` with:
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| file | File | required | CSV or Excel file |
| k | int | 3 | Number of clusters |
| auto_k | bool | false | Auto-select k by silhouette |
| scale | bool | true | Standardize features |
| max_k | int | 8 | Max k to evaluate |