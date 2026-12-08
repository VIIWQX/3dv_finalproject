"""An RGB residual model trained on newly visible background colors."""

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter


CHECKPOINT = Path(__file__).resolve().parent / "profiles" / "patch_texture_mlp.npz"
SHAPES = ((12, 24), (24,), (24, 3), (3,))


def texture_features(observed, painted, missing, samples):
    known = ~missing
    y, x = np.where(samples & missing)
    if not known.any() or not len(x):
        return y[:0], x[:0], np.empty((0, 12), dtype=np.float32)
    distance, nearest = distance_transform_edt(missing, return_indices=True)
    known_float = known.astype(np.float32)
    rgb = observed.astype(np.float32) / 255
    colors = rgb * known_float[..., None]
    local_density = uniform_filter(known_float, size=11)[y, x]
    local_mean = uniform_filter(colors, size=(11, 11, 1))[y, x] / np.maximum(local_density[:, None], .01)
    nearest_color = rgb[nearest[0, y, x], nearest[1, y, x]]
    local_mean = np.where(local_density[:, None] > .01, local_mean, nearest_color)
    features = np.column_stack((painted[y, x].astype(np.float32) / 255, nearest_color, local_mean,
                                np.minimum(16, distance[y, x]) / 16, local_density,
                                (y + .5) / observed.shape[0]))
    return y, x, np.ascontiguousarray(features, dtype=np.float32)


class TexturePrior:
    def __init__(self, mean, scale, weights):
        self.mean, self.scale, self.weights = mean, scale, weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as checkpoint:
            mean, scale = checkpoint["mean"], checkpoint["scale"]
            weights = [checkpoint[f"parameter_{index}"] for index in range(4)]
        if (mean.shape != (12,) or scale.shape != mean.shape or (scale <= 0).any()
                or tuple(array.shape for array in weights) != SHAPES
                or not all(np.isfinite(array).all() for array in (mean, scale, *weights))):
            raise ValueError("Invalid texture checkpoint")
        return cls(mean, scale, weights)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".npz.part")
        with staged.open("wb") as stream:
            np.savez(stream, mean=self.mean, scale=self.scale,
                     **{f"parameter_{index}": param for index, param in enumerate(self.weights)})
        staged.replace(path)

    def predict(self, features):
        x = (features - self.mean) / self.scale
        hidden = np.tanh(x @ self.weights[0] + self.weights[1])
        correction = np.clip(hidden @ self.weights[2] + self.weights[3], -.12, .12)
        return np.clip(features[:, :3] + correction, 0, 1)

    def __call__(self, observed, painted, missing, supported):
        y, x, features = texture_features(observed, painted, missing, supported)
        texture = painted.copy()
        texture[y, x] = np.rint(self.predict(features) * 255).astype(np.uint8)
        return texture


def color_metrics(expected, actual):
    error = expected - actual
    return {"pixels": len(expected), "mae_255": float(255 * np.mean(np.abs(error))),
            "rmse_255": float(255 * np.sqrt(np.mean(error**2)))}


def train(features, targets, validation, epochs, seed=2026):
    rng = np.random.default_rng(seed)
    mean, scale = features.mean(axis=0), np.maximum(.025, features.std(axis=0))
    x = (features - mean) / scale
    w1 = rng.normal(0, .16, SHAPES[0]).astype(np.float32)
    b1, w2, b2 = (np.zeros(shape, dtype=np.float32) for shape in SHAPES[1:])
    params = [w1, b1, w2, b2]
    model = TexturePrior(mean, scale, params)
    trace = []
    vx, vy = validation
    best_mae = color_metrics(vy, vx[:, :3])["mae_255"]
    best, best_epoch = [param.copy() for param in params], 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 256):
            batch = order[start:start + 256]
            h = np.tanh(x[batch] @ w1 + b1)
            error = features[batch, :3] + h @ w2 + b2 - targets[batch]
            dy = np.clip(error, -.06, .06) / len(batch)
            dh = (dy @ w2.T) * (1 - h**2)
            gradients = (x[batch].T @ dh, dh.sum(axis=0), h.T @ dy, dy.sum(axis=0))
            for param, gradient in zip(params, gradients):
                param -= .20 * (gradient + .0003 * param)
        metric = color_metrics(vy, model.predict(vx))
        trace.append({"epoch": epoch, **metric})
        if metric["mae_255"] < best_mae:
            best_mae, best_epoch = metric["mae_255"], epoch
            best = [param.copy() for param in params]
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:02d} RGB validation MAE={metric['mae_255']:.3f}", flush=True)
    return TexturePrior(mean, scale, best), best_epoch, trace
