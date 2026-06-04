import itertools
import math

import torch
import torch.nn.functional as F


class WeightedFusion:
    def __init__(self, weights):
        self.weights = weights

    def fuse(self, features):
        fused = None
        for k, v in features.items():
            if k in self.weights:
                term = float(self.weights[k]) * F.normalize(v, p=2, dim=1)
                fused = term if fused is None else fused + term
        if fused is None:
            raise ValueError("No matching features")
        return F.normalize(fused, p=2, dim=1)


class ShapleyFusion:
    def __init__(self, feature_names):
        self.feature_names = feature_names
        self.n = len(feature_names)

    def coalition_embedding(self, features, coalition):
        if not coalition:
            return torch.zeros_like(features[self.feature_names[0]])
        z = None
        for name in coalition:
            f = F.normalize(features[name], p=2, dim=1)
            z = f if z is None else z + f
        return F.normalize(z, p=2, dim=1)

    def exact_global_shapley(self, qf, gf, qids, gids, max_gallery_negatives=20):
        cache = {}
        N = set(self.feature_names)

        def val(coal):
            coal = tuple(sorted(coal))
            if coal in cache:
                return cache[coal]
            q = self.coalition_embedding(qf, coal)
            g = self.coalition_embedding(gf, coal)
            sim = q @ g.T
            vals = []
            for i in range(sim.shape[0]):
                same = gids == qids[i]
                diff = ~same
                if same.sum() == 0 or diff.sum() == 0:
                    continue
                pos = sim[i][same].max()
                negs = sim[i][diff]
                if max_gallery_negatives:
                    neg = torch.topk(negs, k=min(max_gallery_negatives, negs.numel())).values.max()
                else:
                    neg = negs.max()
                vals.append(pos - neg)
            out = torch.stack(vals).mean() if vals else torch.tensor(0.0, device=q.device)
            cache[coal] = out
            return out

        shp = {n: torch.tensor(0.0, device=qids.device) for n in self.feature_names}
        for i in self.feature_names:
            others = list(N - {i})
            for r in range(len(others) + 1):
                for S in itertools.combinations(others, r):
                    coef = math.factorial(len(S)) * math.factorial(self.n - len(S) - 1) / math.factorial(self.n)
                    shp[i] += coef * (val(tuple(list(S) + [i])) - val(S))
        return {k: float(v.detach().cpu()) for k, v in shp.items()}

    @staticmethod
    def positive_normalized_weights(shapley_values):
        """
        Original hard interpretation: negative Shapley values are clipped to zero.
        This is useful for analysis, but can collapse to one weak feature in early MVPs.
        """
        pos = {k: max(0.0, float(v)) for k, v in shapley_values.items()}
        s = sum(pos.values())
        return {k: (v / s if s > 1e-12 else 1 / len(pos)) for k, v in pos.items()}

    @staticmethod
    def softmax_weights(shapley_values, temperature=0.05):
        """
        Stable Shapley weights. Keeps all features, but gives more weight to features
        with higher marginal contribution. This is safer for PRCC with an unfine-tuned backbone.
        """
        keys = list(shapley_values.keys())
        values = torch.tensor([float(shapley_values[k]) for k in keys], dtype=torch.float32)
        weights = torch.softmax(values / temperature, dim=0).tolist()
        return {k: float(w) for k, w in zip(keys, weights)}

    @staticmethod
    def residual_weights(shapley_values, base_weights, alpha=0.30, temperature=0.05):
        """
        Practical version for the research MVP:
        final = (1-alpha) * baseline_weighted_fusion + alpha * softmax(Shapley)
        It prevents collapse when raw Shapley values are negative for most features.
        """
        shp = ShapleyFusion.softmax_weights(shapley_values, temperature=temperature)
        keys = list(base_weights.keys())
        mixed = {}
        for k in keys:
            mixed[k] = (1.0 - alpha) * float(base_weights[k]) + alpha * float(shp.get(k, 0.0))
        s = sum(mixed.values())
        return {k: v / s for k, v in mixed.items()}

    def fuse_with_global_weights(self, features, shapley_values, mode="residual", base_weights=None, alpha=0.30, temperature=0.05):
        if mode == "clip_positive":
            weights = self.positive_normalized_weights(shapley_values)
        elif mode == "softmax":
            weights = self.softmax_weights(shapley_values, temperature=temperature)
        elif mode == "residual":
            if base_weights is None:
                weights = self.softmax_weights(shapley_values, temperature=temperature)
            else:
                weights = self.residual_weights(shapley_values, base_weights, alpha=alpha, temperature=temperature)
        else:
            raise ValueError(f"Unknown Shapley fusion mode: {mode}")
        return WeightedFusion(weights).fuse(features)
