"""Train and apply session-level behaviour models on a fixed feature contract."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ml.features import behaviour


def numeric(frame):
    return frame[list(behaviour.FORMULAS)].astype(float).replace([np.inf, -np.inf], np.nan)


def transform(model, frame):
    fields = model["fields"]
    values = frame[fields].astype(float).replace([np.inf, -np.inf], np.nan)
    return model["scaler"].transform(values.fillna(model["medians"]))


def scores(x, labels):
    valid = 1 < len(set(labels)) < len(labels)
    return {key: float(metric(x, labels)) if valid else None for key, metric in (
        ("silhouette", silhouette_score), ("davies_bouldin", davies_bouldin_score),
        ("calinski_harabasz", calinski_harabasz_score))}


def fit(frame, seed=42):
    train = frame.loc[frame.split.eq("train")]
    validation = frame.loc[frame.split.eq("validation")]
    values = numeric(train)
    medians = values.median()
    imputed = values.fillna(medians)
    selection = behaviour.screen(imputed.assign(split="train"))
    fields = selection["recommended"]
    if not fields or len(train) < 3 or validation.empty:
        raise ValueError("Need variable training features, three training sessions and validation sessions")
    scaler = StandardScaler().fit(imputed[fields])
    model = dict(fields=fields, medians=medians[fields].to_dict(), scaler=scaler)
    x, v = transform(model, train), transform(model, validation)
    cap = min(5, len(x) - 1, len(np.unique(x, axis=0)))
    if cap < 2:
        raise ValueError("Insufficient distinct training sessions for clustering")
    metrics = dict(seed=seed, selection=selection, kmeans=[], gmm=[])
    km_candidates, gm_candidates = [], []
    for k in range(2, cap + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)
        train_scores = scores(x, km.labels_)
        vs = scores(v, km.predict(v))["silhouette"]
        metrics["kmeans"].append(dict(k=k, inertia=km.inertia_, **train_scores,
                                      sizes=np.bincount(km.labels_, minlength=k).tolist(),
                                      validation_silhouette=vs))
        km_candidates.append((vs if vs is not None else -np.inf,
                              train_scores["silhouette"], -k, km))
    for k in range(1, cap + 1):
        gm = GaussianMixture(k, covariance_type="diag", reg_covar=.1, n_init=5,
                             random_state=seed).fit(x)
        ll = float(gm.score(v))
        metrics["gmm"].append(dict(k=k, converged=bool(gm.converged_), bic=gm.bic(x),
                                   aic=gm.aic(x), validation_log_likelihood=ll))
        if gm.converged_:
            gm_candidates.append((ll, -gm.bic(x), -k, gm))
    if not gm_candidates:
        raise ValueError("No GMM candidate converged")
    km, gm = max(km_candidates)[-1], max(gm_candidates)[-1]
    rank = np.linalg.matrix_rank(x - x.mean(axis=0))
    pca = PCA(n_components=min(2, int(rank)), svd_solver="full").fit(x)
    model.update(kmeans=km, gmm=gm, pca=pca)
    metrics.update(selected_k=km.n_clusters, selected_components=gm.n_components,
                   explained_variance=pca.explained_variance_.tolist(),
                   explained_variance_ratio=pca.explained_variance_ratio_.tolist())
    # Sensitivity to removing one training session, conditional on the fixed representation.
    stability = {}
    for name, estimator in (("kmeans", km), ("gmm", gm)):
        original = estimator.predict(x)
        aris = []
        for i in range(len(x)):
            subset = np.delete(x, i, axis=0)
            if len(np.unique(subset, axis=0)) >= (km.n_clusters if name == "kmeans" else gm.n_components):
                refit = clone(estimator).fit(subset)
                if getattr(refit, "converged_", True):
                    aris.append(float(adjusted_rand_score(original, refit.predict(x))))
        stability[name] = aris
    metrics["leave_one_session_out_ari"] = stability
    return model, metrics


def predict(model, frame):
    x = transform(model, frame)
    output = pd.DataFrame(index=frame.index)
    output["kmeans"] = model["kmeans"].predict(x)
    output["gmm"] = model["gmm"].predict(x)
    for i, column in enumerate(model["gmm"].predict_proba(x).T):
        output[f"prob_{i}"] = column
    for i, column in enumerate(model["pca"].transform(x).T, 1):
        output[f"PC{i}"] = column
    return output
