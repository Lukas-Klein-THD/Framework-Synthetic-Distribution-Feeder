import numpy as np

from plugins.conditional.quantum.executor import probabilities

def loss(values, circuit, basis_map, target) -> float:
    """Cross-entropy loss of the circuit's outcome probabilities vs the target distribution."""
    probs = probabilities(circuit, values)
    p, leakage = basis_map.outcome_probs(probs)
    return float(-np.sum(target * np.log2(p + 1e-12)))

def gradient(values, circuit, basis_map, target) -> np.ndarray:
    values = np.asarray(values, dtype=float)

    probs = probabilities(circuit, values)
    p, leakage = basis_map.outcome_probs(probs)

    grad = np.zeros_like(values)

    for i in range(len(values)):
        # Shift parameter i by +pi/2 and -pi/2
        shift = np.zeros_like(values)
        shift[i] = np.pi / 2

        probs_plus = probabilities(circuit, values + shift)
        p_plus, _ = basis_map.outcome_probs(probs_plus)

        probs_minus = probabilities(circuit, values - shift)
        p_minus, _ = basis_map.outcome_probs(probs_minus)

        # Derivative of the loss w.r.t. parameter i
        dp = (p_plus - p_minus) / 2
        grad[i] = -np.sum(target * dp / (p + 1e-12)) / np.log(2)

    return grad

def train(circuit, basis_map, target, config) -> tuple[np.ndarray, list[float]]:
    """Train the circuit to match the target distribution over outcomes."""
    # Starting angles
    rng = np.random.default_rng(config.seed)
    values = rng.uniform(0, 2 * np.pi, len(circuit.parameters))
    losses = []

    for _ in range(config.iterations):
        l = loss(values, circuit, basis_map, target)
        losses.append(l)

        g = gradient(values, circuit, basis_map, target)
        values -= config.lr * g

    return values, losses