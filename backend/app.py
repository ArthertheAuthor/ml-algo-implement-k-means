from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import io, base64, traceback, warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

COLORS = ['#FF6B6B','#4ECDC4','#45B7D1','#96CEB4','#FFEAA7','#DDA0DD','#98D8C8','#F7DC6F','#BB8FCE','#85C1E9']

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130, facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded

def style_ax(ax, fig, title):
    fig.patch.set_facecolor('#0f0f1a')
    ax.set_facecolor('#0f0f1a')
    ax.tick_params(colors='#aaa', labelsize=9)
    ax.xaxis.label.set_color('#aaa')
    ax.yaxis.label.set_color('#aaa')
    ax.title.set_color('#e0e0ff')
    ax.title.set_fontsize(12)
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(title)

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        file = request.files.get('file')
        k = int(request.form.get('k', 3))
        auto_k = request.form.get('auto_k', 'false') == 'true'
        scale = request.form.get('scale', 'true') == 'true'
        max_k = int(request.form.get('max_k', 10))

        if not file:
            return jsonify({'error': 'No file uploaded'}), 400

        fname = file.filename.lower()
        if fname.endswith('.csv'):
            df = pd.read_csv(file)
        elif fname.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file)
        else:
            return jsonify({'error': 'Only CSV or Excel files supported'}), 400

        # Drop non-numeric columns
        numeric_df = df.select_dtypes(include=[np.number]).dropna()
        if numeric_df.shape[1] < 1:
            return jsonify({'error': 'No numeric columns found in dataset'}), 400
        if numeric_df.shape[0] < 2:
            return jsonify({'error': 'Not enough data rows after dropping NaNs'}), 400

        X = numeric_df.values
        feature_names = list(numeric_df.columns)

        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X) if scale else X

        results = {}
        results['rows'] = int(numeric_df.shape[0])
        results['cols'] = int(numeric_df.shape[1])
        results['features'] = feature_names
        results['dropped_cols'] = [c for c in df.columns if c not in feature_names]

        # Elbow + Silhouette
        max_k_clamp = min(max_k, numeric_df.shape[0] - 1, 10)
        inertias, sil_scores, k_range = [], [], list(range(2, max_k_clamp + 1))
        for ki in k_range:
            km = KMeans(n_clusters=ki, init='k-means++', n_init=10, random_state=42)
            km.fit(X_scaled)
            inertias.append(float(km.inertia_))
            sil_scores.append(float(silhouette_score(X_scaled, km.labels_)))

        # Auto-select k by best silhouette
        if auto_k:
            k = k_range[int(np.argmax(sil_scores))]

        results['selected_k'] = k
        results['k_range'] = k_range
        results['inertias'] = inertias
        results['silhouette_scores'] = [round(s, 4) for s in sil_scores]

        # Final model
        km_final = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        km_final.fit(X_scaled)
        labels = km_final.labels_
        centroids = km_final.cluster_centers_

        results['inertia'] = round(float(km_final.inertia_), 4)
        sil = silhouette_score(X_scaled, labels) if k > 1 else 0
        results['silhouette_score'] = round(float(sil), 4)

        # Cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        results['cluster_sizes'] = {int(u): int(c) for u, c in zip(unique, counts)}

        # Centroid info (original scale)
        centroids_orig = scaler.inverse_transform(centroids) if scale else centroids
        results['centroids'] = {
            int(i): {feature_names[j]: round(float(centroids_orig[i][j]), 4) for j in range(len(feature_names))}
            for i in range(k)
        }

        # Cluster assignments sample
        labeled_df = numeric_df.copy()
        labeled_df['Cluster'] = labels
        results['sample'] = labeled_df.head(20).to_dict(orient='records')

        images = {}

        # 1. Elbow plot
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(k_range, inertias, 'o-', color='#4ECDC4', linewidth=2, markersize=6)
        if auto_k or True:
            ax.axvline(x=k, color='#FF6B6B', linestyle='--', alpha=0.8, label=f'k={k}')
            ax.legend(facecolor='#1a1a2e', edgecolor='#333', labelcolor='#ccc')
        ax.set_xlabel('Number of Clusters (k)')
        ax.set_ylabel('Inertia')
        style_ax(ax, fig, 'Elbow Method')
        images['elbow'] = fig_to_b64(fig)

        # 2. Silhouette plot
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(k_range, sil_scores, 's-', color='#96CEB4', linewidth=2, markersize=6)
        ax.axvline(x=k, color='#FF6B6B', linestyle='--', alpha=0.8, label=f'k={k}')
        ax.legend(facecolor='#1a1a2e', edgecolor='#333', labelcolor='#ccc')
        ax.set_xlabel('Number of Clusters (k)')
        ax.set_ylabel('Silhouette Score')
        style_ax(ax, fig, 'Silhouette Score vs k')
        images['silhouette'] = fig_to_b64(fig)

        # 3. Scatter (first 2 features)
        if len(feature_names) >= 2:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for ci in range(k):
                mask = labels == ci
                ax.scatter(X[mask, 0], X[mask, 1],
                           c=COLORS[ci % len(COLORS)], label=f'Cluster {ci}',
                           alpha=0.75, s=45, edgecolors='none')
            # centroids in original scale
            ax.scatter(centroids_orig[:, 0], centroids_orig[:, 1],
                       c='white', marker='X', s=180, zorder=5, edgecolors='#333', linewidths=0.8, label='Centroids')
            ax.set_xlabel(feature_names[0])
            ax.set_ylabel(feature_names[1])
            ax.legend(facecolor='#1a1a2e', edgecolor='#333', labelcolor='#ccc', fontsize=8)
            style_ax(ax, fig, f'Clusters ({feature_names[0]} vs {feature_names[1]})')
            images['scatter'] = fig_to_b64(fig)

        # 4. Cluster size bar chart
        fig, ax = plt.subplots(figsize=(5, 3.5))
        bar_colors = [COLORS[i % len(COLORS)] for i in range(k)]
        bars = ax.bar([f'C{i}' for i in range(k)],
                      [results['cluster_sizes'][i] for i in range(k)],
                      color=bar_colors, edgecolor='none', width=0.6)
        for bar, val in zip(bars, [results['cluster_sizes'][i] for i in range(k)]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    str(val), ha='center', va='bottom', color='#ccc', fontsize=9)
        ax.set_xlabel('Cluster')
        ax.set_ylabel('Data Points')
        style_ax(ax, fig, 'Cluster Sizes')
        images['bar'] = fig_to_b64(fig)

        results['images'] = images
        return jsonify(results)

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Simple predict endpoint - not persisting model state in this lite version
        return jsonify({'message': 'Re-upload your dataset and use the main /analyze endpoint.'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5050)