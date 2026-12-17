from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

#: rotations applied to every qubit in each block, in order (RZ-RX-RZ: any single-qubit unitary)
ROTATIONS = ("rz", "rx", "rz")


def build_circuit(n_qubits: int, n_layers: int, pairs: list[tuple[int, int]]):
    """Returns the circuit and its list of angle parameters.

    Each layer is one rotation block on every qubit followed by a CX on each pair;
    a final rotation block closes the circuit.  Every rotation has its own angle:
    (n_layers + 1) * n_qubits * len(ROTATIONS) angles in total.
    """
    qc = QuantumCircuit(n_qubits)
    theta = ParameterVector("theta", (n_layers + 1) * n_qubits * len(ROTATIONS))
    angles = iter(theta)

    def rotation_block():
        for i in range(n_qubits):
            for gate in ROTATIONS:
                getattr(qc, gate)(next(angles), i)

    for _ in range(n_layers):
        rotation_block()
        # Layer of entangling gates with the given pairs of qubits
        for i, j in pairs:
            qc.cx(i, j)

    # final rotation block
    rotation_block()
    return qc, theta
