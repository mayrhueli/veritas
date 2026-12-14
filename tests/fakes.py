"""Stand-ins for the two services, with fixed answers."""
from veritas.schemas import (
    EFResponse,
    LocalExplainResponse,
    PrototypeItem,
    RefinementResponse,
    SHAPResponse,
    SRResultResponse,
)

NAMES = ["a", "b", "c"]
EXPRESSION = "2*a - x1 + 0.5*c"


class FakeSymex:
    def __init__(self, converged=True):
        self.converged = converged
        self.requests = []

    def health(self):
        return True

    def fit(self, req):
        self.requests.append(req)
        return SRResultResponse(
            expression_str=EXPRESSION, r2_train=0.9, r2_test=0.8, complexity=7, feature_names=NAMES
        )

    def explain(self, req):
        self.requests.append(req)
        return RefinementResponse(
            explanation="global text", c_star=1 if self.converged else -1,
            converged=self.converged, latency_s=1.5,
            delta_c0=None, delta_c1=0.0, delta_c2=-1.0, delta_c3=-1.0, delta_c4=-1.0,
        )


class FakeSimpactx:
    def __init__(self):
        self.requests = []

    def health(self):
        return False

    def shap(self, req):
        self.requests.append(req)
        return SHAPResponse(
            global_importance={"a": 0.9, "b": 0.5, "c": 0.2},
            local_values={"a": 0.4, "b": -0.3, "c": 0.1},
        )

    def prototypes(self, req):
        self.requests.append(req)
        return [PrototypeItem(index=3, feature_values={"a": 0.1}, target_value=1.0,
                              distance_to_instance=0.2)]

    def explain(self, req):
        self.requests.append(req)
        ef = EFResponse(
            direction_accuracy=1.0, top_k_coverage=1.0, rank_correlation=1.0, composite=1.0,
            k=3, wrong_direction_features=[], missing_top_k_features=[],
        )
        return LocalExplainResponse(
            explanation="local text", ef=ef, rounds_used=1, converged=True, latency_s=0.5
        )