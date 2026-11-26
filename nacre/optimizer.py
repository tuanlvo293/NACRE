"""Genetic search and local PCA residuals for NACRE."""
from dataclasses import dataclass
import hashlib
import time

import numpy as np
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

TERMS = {'none': ('density',), 'knn': ('density', 'knn'),
         'residual': ('density', 'tangent')}


class IdentityCoordinates:
    def transform(self, X): return np.asarray(X)
    def inverse_transform(self, X): return np.asarray(X)

def tangent_residual(candidates, reference, nn, rank, normalized=False):
    """Exact candidate-specific local PCA; no query/candidate enters the fit."""
    if len(candidates) == 0:
        return np.empty(0)
    indices = nn.kneighbors(candidates, return_distance=False)
    neighbors = reference[indices]
    mu = neighbors.mean(axis=1)
    centered = neighbors - mu[:, None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    r = min(rank, reference.shape[1]-1, neighbors.shape[1]-1)
    basis = vt[:, :r]
    diff = candidates-mu
    coords = np.einsum('nrd,nd->nr', basis, diff)
    residual = diff-np.einsum('nrd,nr->nd', basis, coords)
    if normalized:
        return np.linalg.norm(residual, axis=1)/(np.linalg.norm(diff, axis=1)+1e-12)
    return np.mean(residual**2, axis=1)


@dataclass
class CFResult:
    counterfactuals: np.ndarray
    predictions: np.ndarray
    scores: np.ndarray
    losses: np.ndarray
    runtime: float
    n_iter: int
    history: dict


class GeneticCF:
    """Fixed-budget optimization in full standardized coordinates.

    Each generation proposes population_size candidates, including retained
    elites. Identical candidates are evaluated once via an exact cache. Selection
    returns at most N distinct valid candidates from the evaluated archive;
    there is no invalid-output or external nearest-normal fallback.
    """
    def __init__(self, detector=None, scaler=None,
                 lambda_proximity=.1, lambda_density=2., lambda_manifold=.5,
                 n_neighbors_density=10, n_neighbors_manifold=40,
                 local_tangent_dim=3, population_size=100, elite_size=10,
                 max_iter=100, mutation_prob=.2, mutation_scale=.5,
                 random_state=42, locality='knn', normalize_losses=True,
                 calibration_seed=1729, **kwargs):
        if locality not in TERMS:
            raise ValueError(locality)
        if not 0 < elite_size < population_size or max_iter < 1:
            raise ValueError('Require 0 < elites < population and positive generations')
        self.detector = detector
        self.scaler = scaler
        self.lambda_proximity = lambda_proximity
        self.lambda_density = lambda_density
        self.lambda_manifold = lambda_manifold
        self.n_neighbors_density = n_neighbors_density
        self.n_neighbors_manifold = n_neighbors_manifold
        self.local_tangent_dim = local_tangent_dim
        self.population_size = population_size
        self.elite_size = elite_size
        self.max_iter = max_iter
        self.mutation_prob = mutation_prob
        self.mutation_scale = mutation_scale
        self.random_state = random_state
        self.locality = locality
        self.normalize_losses = normalize_losses
        self.calibration_seed = calibration_seed
        self.rng = np.random.default_rng(random_state)

    def fit(self, X_train, y_train=None):
        self.X_train_ = np.asarray(X_train, dtype=float)
        self.scaler_ = self.scaler or StandardScaler()
        self.X_train_scaled_ = self.scaler_.fit_transform(self.X_train_)
        X = self.X_train_scaled_
        n, d = X.shape
        if n < 3:
            raise ValueError('At least three fit normals required')
        self.detector_ = self.detector if self.detector is not None else LocalOutlierFactor(
            n_neighbors=min(20, n-1), contamination=.05, novelty=True, n_jobs=1)
        self.detector_.fit(X)
        self.pca_ = IdentityCoordinates()
        self.Z_train_ = X.copy()
        self.z_min_, self.z_max_ = X.min(0), X.max(0)
        self.density_model_ = LocalOutlierFactor(n_neighbors=min(self.n_neighbors_density, n-1),
                                                novelty=True, n_jobs=1).fit(X)
        self.nn_model_ = NearestNeighbors(n_neighbors=min(self.n_neighbors_manifold, n), n_jobs=1).fit(X)
        rng = np.random.default_rng(self.calibration_seed)
        # The calibration sample is independent of the optimizer seed.
        reference = X[rng.integers(n, size=256)] + rng.normal(0, .5, size=(256, d))
        self.reference_sha256_ = hashlib.sha256(reference.tobytes()).hexdigest()
        components = self._components(reference, X.mean(0, keepdims=True), all_terms=True)
        self.loss_scales_ = {}
        for key, values in components.items():
            # Validity hinge may vanish on all reference points: use score spread.
            raw = self.detector_.decision_function(reference) if key == 'label' else values
            spread = float(np.quantile(raw, .75)-np.quantile(raw, .25))
            fallback = float(np.mean(np.abs(raw)))
            self.loss_scales_[key] = max(spread, fallback*1e-3, 1e-8)
        return self

    def _manifold_loss(self, candidates):
        return tangent_residual(candidates, self.X_train_scaled_, self.nn_model_, self.local_tangent_dim)

    def _components(self, candidates, query, all_terms=False):
        terms = set(TERMS[self.locality])
        score = self.detector_.decision_function(candidates)
        result = {'label': np.maximum(0, -score), 'proximity': np.mean((candidates-query)**2, axis=1)}
        if 'density' in terms or all_terms:
            result['density'] = -self.density_model_.score_samples(candidates)
        if terms.intersection({'knn', 'tangent'}) or all_terms:
            distances, indices = self.nn_model_.kneighbors(candidates)
            if 'knn' in terms or all_terms:
                result['knn'] = np.mean(distances**2, axis=1)/candidates.shape[1]
            if 'tangent' in terms or all_terms:
                neighbors = self.X_train_scaled_[indices]
                mu = neighbors.mean(1)
                _, _, vt = np.linalg.svd(neighbors-mu[:, None, :], full_matrices=False)
                r = min(self.local_tangent_dim, candidates.shape[1]-1, len(indices[0])-1)
                basis = vt[:, :r]
                diff = candidates-mu
                projection = np.einsum('nrd,nr->nd', basis, np.einsum('nrd,nd->nr', basis, diff))
                result['tangent'] = np.mean((diff-projection)**2, axis=1)
        return result

    def _compute_loss(self, candidates, query):
        result = self._components(candidates, query)
        weights = {'label': 1., 'proximity': self.lambda_proximity, 'density': self.lambda_density,
                   'knn': self.lambda_manifold, 'tangent': self.lambda_manifold}
        result['total'] = sum(weights[key]*value/(self.loss_scales_[key] if self.normalize_losses else 1.)
                              for key, value in result.items())
        return result

    def _initialize_population(self, z_query):
        n_local = (self.population_size-1)//2
        local = z_query+self.rng.normal(0, self.mutation_scale, size=(n_local, len(z_query)))
        global_points = self.Z_train_[self.rng.integers(len(self.Z_train_), size=self.population_size-1-n_local)]
        return np.clip(np.vstack([z_query, local, global_points]), self.z_min_, self.z_max_)

    def _next_generation(self, population):
        top = population[:max(self.elite_size, len(population)//2)]
        count = self.population_size-self.elite_size
        parents = self.rng.integers(len(top), size=(count, 2))
        mask = self.rng.random((count, population.shape[1])) < .5
        children = np.where(mask, top[parents[:, 0]], top[parents[:, 1]])
        mutation = self.rng.random(children.shape) < self.mutation_prob
        children += mutation*self.rng.normal(0, self.mutation_scale, size=children.shape)
        return np.clip(np.vstack([population[:self.elite_size], children]), self.z_min_, self.z_max_)

    def generate(self, x_query, n_counterfactuals=5):
        started = time.perf_counter()
        query = self.scaler_.transform(np.asarray(x_query, dtype=float).reshape(1, -1))
        self.rng = np.random.default_rng(self.random_state)
        population = self._initialize_population(self.pca_.transform(query)[0])
        initial_sha = hashlib.sha256(population.tobytes()).hexdigest()
        cache, archive, history = {}, [], {'best_loss': []}
        for iteration in range(self.max_iter):
            candidates = self.pca_.inverse_transform(population)
            unique, inverse = np.unique(candidates, axis=0, return_inverse=True)
            keys = [x.tobytes() for x in unique]
            unseen = [i for i, key in enumerate(keys) if key not in cache]
            if unseen:
                fresh = unique[unseen]
                losses = self._compute_loss(fresh, query)['total']
                # Explicit predict handles estimator-specific boundary equality.
                valid = self.detector_.predict(fresh) == 1
                for i, x, loss, ok in zip(unseen, fresh, losses, valid):
                    cache[keys[i]] = float(loss)
                    if ok: archive.append((float(loss), x.copy()))
            totals = np.array([cache[key] for key in keys])[inverse]
            order = np.argsort(totals, kind='stable')
            population = population[order]
            history['best_loss'].append(float(totals[order[0]]))
            if iteration+1 < self.max_iter:
                population = self._next_generation(population)
        archive.sort(key=lambda entry: entry[0])
        selected, losses = [], []
        seen = set()
        for loss, candidate in archive:
            key = np.round(candidate, 10).tobytes()
            if key not in seen:
                selected.append(candidate); losses.append(loss); seen.add(key)
            if len(selected) == n_counterfactuals: break
        scaled = np.array(selected).reshape(-1, query.shape[1])
        cfs = self.scaler_.inverse_transform(scaled) if len(scaled) else scaled
        scores = self.detector_.decision_function(scaled) if len(scaled) else np.empty(0)
        preds = (self.detector_.predict(scaled) == 1).astype(int) if len(scaled) else np.empty(0, dtype=int)
        history.update(initial_population_sha256=initial_sha,
                       candidate_proposals=self.population_size*self.max_iter,
                       unique_candidate_evaluations=len(cache),
                       loss_scales=self.loss_scales_, reference_sha256=self.reference_sha256_)
        return CFResult(cfs, preds, scores, np.array(losses), time.perf_counter()-started,
                          self.max_iter, history)
