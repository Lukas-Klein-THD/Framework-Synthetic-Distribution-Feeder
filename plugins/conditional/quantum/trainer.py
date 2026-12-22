import numpy as np

from plugins.conditional.quantum.executor import probabilities

def kl_loss(values, circuit, basis_map, target) -> float:
    """Cross-entropy in bits of the circuit's outcome probabilities against the target.

    The outcome probabilities are not renormalised, so leakage is paid for here: mass on
    basis states that stand for no outcome lowers every p and raises the loss.
    """
    probs = probabilities(circuit, values)
    p, leakage = basis_map.outcome_probs(probs)
    return float(-np.sum(target * np.log2(p + 1e-12)))

def kl_gradient(values, circuit, basis_map, target) -> np.ndarray:
    """Parameter-shift gradient of ``kl_loss``."""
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

def kernel_matrix(n_qubits: int, sigmas: list[float]) -> np.ndarray:
    """Mixture-of-Gaussians kernel on the Hamming distance between basis states.

    The distance is between *bit patterns*, so what the kernel calls "close" is whatever
    the encoding made close: under ``split`` that is a pair differing in one conductor,
    under ``index`` it is an accident of the numbering.
    """
    n_states = 2**n_qubits

    # Pairwise Hamming distances: the bits set in i XOR j, counted one qubit at a time and
    # in one byte each.  At 12 qubits there are 17 million pairs, and a sweep holds this
    # once per worker.
    states = np.arange(n_states, dtype=np.int32)
    differs = states[:, None] ^ states[None, :]
    distances = np.zeros((n_states, n_states), dtype=np.uint8)
    for qubit in range(n_qubits):
        distances += ((differs >> qubit) & 1).astype(np.uint8)

    # Mixture of Gaussian kernels.  A distance is one of 0..n_qubits, so the kernel is
    # worked out once per distance and looked up.
    by_distance = np.zeros(n_qubits + 1)
    for sigma in sigmas:
        by_distance += np.exp(-np.arange(n_qubits + 1) / (2 * sigma))

    return (by_distance / len(sigmas))[distances]


def full_target(basis_map, target) -> np.ndarray:
    """Target over all 2**n measurement results: the outcome probabilities at their
    basis states, 0 on results that stand for no outcome (so leakage counts as error)."""
    full = np.zeros(1 << basis_map.n_qubits)
    full[basis_map.basis] = target
    return full


def mmd_loss(values, circuit, K, q_full) -> float:
    """Squared MMD (Liu & Wang 2018, Eq. 1) with exact probabilities: (p - q)^T K (p - q)."""
    diff = probabilities(circuit, values) - q_full
    return float(diff @ K @ diff)


def mmd_gradient(values, circuit, K, q_full) -> np.ndarray:
    """Parameter-shift gradient of the squared MMD (Liu & Wang 2018, Eq. 2).

    dL/dθ_i = 2 (p - q)^T K dp_i with dp_i = (p(θ_i + π/2) - p(θ_i - π/2)) / 2,
    so the factors 2 and 1/2 cancel: dL/dθ_i = (p - q)^T K (p_plus - p_minus).
    """
    values = np.asarray(values, dtype=float)
    weights = K @ (probabilities(circuit, values) - q_full)     # computed once per step
    grad = np.zeros_like(values)
    for i in range(len(values)):
        shift = np.zeros_like(values)
        shift[i] = np.pi / 2
        p_plus = probabilities(circuit, values + shift)
        p_minus = probabilities(circuit, values - shift)
        grad[i] = weights @ (p_plus - p_minus)
    return grad


#: loss names accepted in QCBMConfig.loss
LOSSES = ("kl", "mmd")


def loss_and_gradient(circuit, basis_map, target, config):
    """The (loss, gradient) pair named by ``config.loss``, as functions of the angles.

    "kl" scores the 28 outcomes in bits; "mmd" scores all 2**n measurement results, so
    the two numbers are not comparable — read a loss curve against its own kind only.
    """
    if config.loss not in LOSSES:
        raise ValueError(f"unknown loss {config.loss!r}; known: {LOSSES}")
    if config.loss == "mmd":
        K = kernel_matrix(basis_map.n_qubits, config.mmd_sigmas)
        q_full = full_target(basis_map, target)
        return (lambda v: mmd_loss(v, circuit, K, q_full),
                lambda v: mmd_gradient(v, circuit, K, q_full))
    return (lambda v: kl_loss(v, circuit, basis_map, target),
            lambda v: kl_gradient(v, circuit, basis_map, target))


def step_size(config, t: int) -> float:
    """The learning rate at step ``t`` of ``config.iterations``, counting from 1.

    Adam's update is ``lr * m_hat / sqrt(v_hat)``, and that ratio is about 1 whatever the
    gradient's magnitude: the step stays roughly ``lr`` radians even as the gradient
    collapses near a minimum.  A run that reaches the bottom of its basin therefore keeps
    taking lr-sized steps and walks back out of it, which is what the spikes late in a
    training curve appear to be.  A cosine schedule shrinks the step towards the end of the
    run.  It needs a longer budget to pay: over 1000 steps it cuts the descent short and the
    fit gets worse, over 2000 it matches the fixed rate's fit at 1000 with far fewer spikes
    (results/2026-12-22_training_stability).
    """
    if config.lr_schedule == "none":
        return config.lr
    if config.lr_schedule == "cosine":
        progress = (t - 1) / max(config.iterations - 1, 1)
        floor = config.lr * config.lr_floor
        return floor + 0.5 * (config.lr - floor) * (1 + np.cos(np.pi * progress))
    raise ValueError(f"unknown lr_schedule {config.lr_schedule!r}: "
                     'expected "none" or "cosine"')


def train(circuit, basis_map, target, config) -> tuple[np.ndarray, list[float]]:
    """Train the circuit to match the target distribution over outcomes.

    config.loss picks the loss: "kl" (cross-entropy in bits over the 28 outcomes)
    or "mmd" (squared MMD over all 2**n results, kernel bandwidths config.mmd_sigmas).

    Returns the angles of the *best* step and the loss at every step.  Those are usually
    the last step's angles, because the loss descends; they differ when a run is still
    oscillating when the budget ends, and then the best is the one to keep.  Compare
    ``min(losses)`` against ``losses[-1]``, and where in the history the best sits: a best
    at the final step means the circuit was still improving and the budget was too short.
    """
    loss_fn, grad_fn = loss_and_gradient(circuit, basis_map, target, config)

    # Starting angles
    rng = np.random.default_rng(config.seed)
    values = rng.uniform(0, 2 * np.pi, len(circuit.parameters))
    losses = []
    m = np.zeros_like(values)
    v = np.zeros_like(values)
    best, best_values = np.inf, values.copy()

    for t in range(1, config.iterations + 1):
        l = loss_fn(values)
        losses.append(l)
        if l < best:                       # the angles that actually scored best, not the
            best, best_values = l, values.copy()   # ones the last step happened to leave

        g = grad_fn(values)
        m = config.beta1 * m + (1 - config.beta1) * g
        v = config.beta2 * v + (1 - config.beta2) * g**2
        m_hat = m / (1 - config.beta1**t)
        v_hat = v / (1 - config.beta2**t)
        values -= step_size(config, t) * m_hat / (np.sqrt(v_hat) + config.eps)

    return best_values, losses