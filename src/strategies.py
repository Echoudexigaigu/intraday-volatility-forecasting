"""Train-only median and scaling; asset-aware ID is a separate input."""
import numpy as np
import pandas as pd


class FeatureTransform:
    def __init__(self, strategy, scale=True, native_nan=False):
        self.strategy = strategy
        self.scale = scale
        self.native_nan = native_nan

    @staticmethod
    def _stats(x):
        med = x.median().fillna(0.)
        filled = x.fillna(med)
        return med, filled.mean(), filled.std(ddof=0).replace(0., 1.).fillna(1.)

    def fit(self, x, assets):
        x = x.replace([np.inf, -np.inf], np.nan)
        self.columns = list(x.columns)
        self.global_stats = self._stats(x)
        self.ids = sorted(set(assets))
        self.asset_stats = {}
        if self.strategy == "pooled_with_asset_id":
            a = np.asarray(assets)
            self.asset_stats = {name: self._stats(x.iloc[np.flatnonzero(a == name)])
                                for name in self.ids}
        return self

    def transform(self, x, assets):
        x = x[self.columns].replace([np.inf, -np.inf], np.nan)
        a = np.asarray(assets)
        out = np.empty(x.shape, dtype=np.float32)
        for name in np.unique(a):
            idx = np.flatnonzero(a == name)
            med, mu, sd = self.asset_stats.get(name, self.global_stats)
            part = x.iloc[idx]
            if not self.native_nan:
                part = part.fillna(med)
            if self.scale or self.strategy == "pooled_with_asset_id":
                part = (part - mu) / sd
            out[idx] = part.to_numpy(np.float32)
        if self.strategy == "pooled_with_asset_id":
            onehot = (a[:, None] == np.asarray(self.ids)[None, :]).astype(np.float32)
            out = np.concatenate([out, onehot], axis=1)
        return out
