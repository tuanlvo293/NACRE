"""Finite local polynomial charts fitted exclusively to supplied normal rows."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def polynomial_features(t):
    r = t.shape[-1]
    return np.concatenate([np.ones(t.shape[:-1]+(1,)), t,
                           np.stack([t[..., a]*t[..., b] for a in range(r) for b in range(a, r)], axis=-1)], axis=-1)


class LocalCharts:
    def __init__(self, k=20, rank=1, ridge=.01, anchors=8):
        self.k, self.rank, self.ridge, self.anchors = k, rank, ridge, anchors

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or len(X)<3 or X.shape[1]<2 or not np.isfinite(X).all():
            raise ValueError('Require at least 3 finite rows and 2 dimensions')
        if self.k<3 or self.rank<1 or self.ridge<0 or self.anchors<1:
            raise ValueError('Invalid geometry settings')
        self.X_ = X.copy()
        self.k_ = min(self.k, len(X))
        self.rank_ = min(self.rank, X.shape[1]-1, self.k_-1)
        self.nn_ = NearestNeighbors(n_jobs=1).fit(X)
        distances, indices = self.nn_.kneighbors(X, n_neighbors=min(self.k_+1,len(X)))
        selected = []
        for i, (dist, ids) in enumerate(zip(distances, indices)):
            if len(ids)>self.k_ and np.isclose(dist[self.k_-1],dist[self.k_],rtol=1e-12,atol=1e-14):
                rad = float(dist[self.k_-1])+max(1e-12,float(dist[self.k_-1])*1e-12)
                ds, ix = self.nn_.radius_neighbors(X[i:i+1],radius=rad)
                dist, ids = ds[0], ix[0]
            selected.append(ids[np.lexsort((ids, dist))][:self.k_])
        self.neighbor_ids_ = np.asarray(selected)
        self.means_,self.bases_,self.axes_,self.coefficients_ = [],[],[],[]
        self.linear_bounds_,self.quadratic_bounds_,self.extents_,self.floors_ = [],[],[],[]
        self.fallback_,self.condition_ = [],[]
        p = (self.rank_+1)*(self.rank_+2)//2
        for start in range(0,len(X),128):
            ix = self.neighbor_ids_[start:start+128]
            patch = X[ix];mu=patch.mean(1);centered=patch-mu[:,None]
            _,s,vt = np.linalg.svd(centered,full_matrices=False)
            basis=vt[:,:self.rank_]
            variance=np.mean(centered**2,axis=(1,2))
            floor=np.maximum(1e-4*variance,1e-8)
            axes=np.sqrt(np.maximum(s[:,:self.rank_]**2/(self.k_-1),floor[:,None]))
            coords=np.einsum('nkd,nrd->nkr',centered,basis)
            t=coords/axes[:,None]
            y=centered-np.einsum('nkr,nrd->nkd',coords,basis)
            phi=polynomial_features(t)
            gram=np.einsum('nkp,nkq->npq',phi,phi)/self.k_
            penalty=np.eye(p)*self.ridge;penalty[0,0]=0
            gram+=penalty[None]
            coef=np.zeros((len(patch),p,X.shape[1]));fallback=[];condition=[]
            tol=s[:,0]*max(self.k_,X.shape[1])*np.finfo(float).eps
            actual_rank=(s>tol[:,None]).sum(1)
            for j in range(len(patch)):
                reason=''
                if self.k_<2*p: reason='insufficient_samples'
                elif actual_rank[j]<self.rank_: reason='insufficient_rank'
                elif len(np.unique(patch[j],axis=0))<3: reason='insufficient_distinct_points'
                cond=float(np.linalg.cond(gram[j]));condition.append(cond)
                if not reason:
                    try:
                        coef[j]=np.linalg.solve(gram[j],phi[j].T@y[j]/self.k_)
                        coef[j]-=(coef[j]@basis[j].T)@basis[j]
                    except np.linalg.LinAlgError: reason='singular_solve'
                fallback.append(reason)
            linear=np.mean(y**2,axis=2)
            quadratic=np.mean((y-np.einsum('nkp,npd->nkd',phi,coef))**2,axis=2)
            factor=np.array([1. if reason else self.k_/(self.k_-p) for reason in fallback])
            self.means_.extend(mu);self.bases_.extend(basis);self.axes_.extend(axes);self.coefficients_.extend(coef)
            self.floors_.extend(floor)
            self.linear_bounds_.extend(np.maximum(np.quantile(linear,.95,axis=1),floor))
            self.quadratic_bounds_.extend(np.maximum(factor*np.quantile(quadratic,.95,axis=1),floor))
            self.extents_.extend(np.maximum(np.quantile(np.sum(t**2,axis=2),.95,axis=1),1e-8))
            self.fallback_.extend(fallback);self.condition_.extend(condition)
        for key in ['means_','bases_','axes_','coefficients_','linear_bounds_','quadratic_bounds_','extents_','floors_','condition_']:
            setattr(self,key,np.asarray(getattr(self,key)))
        return self

    def _anchor_ids(self,candidates):
        count=min(self.anchors,len(self.X_))
        ds,ix=self.nn_.kneighbors(candidates,n_neighbors=min(count+1,len(self.X_)))
        output=[]
        for row,(dist,ids) in enumerate(zip(ds,ix)):
            if len(ids)>count and np.isclose(dist[count-1],dist[count],rtol=1e-12,atol=1e-14):
                rad=float(dist[count-1])+max(1e-12,float(dist[count-1])*1e-12)
                dd,ii=self.nn_.radius_neighbors(candidates[row:row+1],radius=rad)
                dist,ids=dd[0],ii[0]
            output.append(ids[np.lexsort((ids,dist))][:count])
        return np.asarray(output)

    def diagnostics(self):
        reasons={reason:self.fallback_.count(reason) for reason in set(self.fallback_) if reason}
        return dict(anchors=len(self.X_),k=self.k_,rank=self.rank_,ridge=self.ridge,
                    fallback_reasons=reasons,fallback_count=sum(reasons.values()),
                    linear_floor_fraction=float(np.mean(self.linear_bounds_<=self.floors_)),
                    quadratic_floor_fraction=float(np.mean(self.quadratic_bounds_<=self.floors_)),
                    max_condition=float(np.max(self.condition_)),
                    quadratic_bound_median=float(np.median(self.quadratic_bounds_)))
