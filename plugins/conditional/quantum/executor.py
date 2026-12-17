import numpy as np
from qiskit.quantum_info import Statevector


def probabilities(circuit, values) -> np.ndarray:
    """Exact probabilities of all 2**n measurement results, for the given angle values."""
    bound_circuit = circuit.assign_parameters(values)
    probs = Statevector(bound_circuit).probabilities()
    return probs