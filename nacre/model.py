"""Normal-Anchored Chart Reconstruction for Explanations."""
import numpy as np
from .optimizer import GeneticCF
from .charts import LocalCharts, polynomial_features


class ChartDecoder:
    def __init__(self,charts,degree): self.charts,self.degree=charts,degree
    def transform(self,X): return np.asarray(X)
    def inverse_transform(self,X):
        c=np.asarray(X,dtype=float).reshape(-1,self.charts.X_.shape[1]);output=[]
        for start in range(0,len(c),256):
            z=c[start:start+256];ids=self.charts._anchor_ids(z)
            diff=z[:,None]-self.charts.means_[ids];basis=self.charts.bases_[ids]
            coords=np.einsum('nad,nard->nar',diff,basis);t=coords/self.charts.axes_[ids]
            factor=np.minimum(1.,np.sqrt(self.charts.extents_[ids]/np.maximum(np.sum(t*t,axis=2),1e-30)))
            clipped=t*factor[:,:,None]
            mapped=self.charts.means_[ids]+np.einsum('nar,nard->nad',clipped*self.charts.axes_[ids],basis)
            if self.degree==2: mapped+=np.einsum('nap,napd->nad',polynomial_features(clipped),self.charts.coefficients_[ids])
            chosen=np.argmin(np.mean((z[:,None]-mapped)**2,axis=2),axis=1)
            output.extend(mapped[np.arange(len(z)),chosen])
        return np.asarray(output).reshape(-1,c.shape[1])


class NACRE(GeneticCF):
    """Fixed defaults k=40, r=3; optional chart/locality ablations."""
    def __init__(self, detector=None, linear=False, knn_penalty=True,
                 chart_ridge=.01, chart_anchors=8, **kwargs):
        super().__init__(detector=detector, locality='knn' if knn_penalty else 'none', **kwargs)
        self.linear = linear
        self.chart_ridge = chart_ridge
        self.chart_anchors = chart_anchors

    def fit(self, X, y_train=None):
        super().fit(X, y_train)
        chart = LocalCharts(k=self.n_neighbors_manifold, rank=self.local_tangent_dim,
                            ridge=self.chart_ridge, anchors=self.chart_anchors).fit(self.X_train_scaled_)
        r=chart.rank_;d=chart.X_.shape[1];p=(r+1)*(r+2)//2
        selected=[];bic_differences=[]
        for start in range(0,len(chart.X_),128):
            ids=chart.neighbor_ids_[start:start+128]
            centered=chart.X_[ids]-chart.means_[start:start+128,None]
            basis=chart.bases_[start:start+128]
            coords=np.einsum('nkd,nrd->nkr',centered,basis)
            t=coords/chart.axes_[start:start+128,None]
            y=centered-np.einsum('nkr,nrd->nkd',coords,basis)
            predicted=np.einsum('nkp,npd->nkd',polynomial_features(t),chart.coefficients_[start:start+128])
            sse1=np.sum(y*y,axis=(1,2));sse2=np.sum((y-predicted)**2,axis=(1,2))
            count=chart.k_*(d-r)
            # Protect exact/near-exact linear supports from numerical curvature.
            floor=chart.floors_[start:start+128]*chart.k_*d
            delta=count*np.log(np.maximum(sse2,floor)/np.maximum(sse1,floor))+p*(d-r)*np.log(chart.k_)
            keep=(delta<0)&(sse1>floor)
            selected.extend(keep);bic_differences.extend(delta)
        selected_quadratic=np.asarray(selected)
        chart.coefficients_[~selected_quadratic]=0
        bic_differences=np.asarray(bic_differences)
        self.pca_ = ChartDecoder(chart, 1 if self.linear else 2)
        self.support_chart_diagnostics_ = chart.diagnostics()
        self.support_chart_diagnostics_['selected_quadratic_fraction'] = float(selected_quadratic.mean())
        return self

    def generate(self, *args, **kwargs):
        result = super().generate(*args, **kwargs)
        result.history['support_chart_diagnostics'] = self.support_chart_diagnostics_
        return result
