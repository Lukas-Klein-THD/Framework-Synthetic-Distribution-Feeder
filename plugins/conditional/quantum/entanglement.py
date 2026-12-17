def linear(layout) -> list[tuple[int, int]]:
    """Each qubit linked to the next: (0,1), (1,2), ..."""
    return [(i, i + 1) for i in range(layout.n_qubits - 1)]


def register_pairs(layout) -> list[tuple[int, int]]:
    """All pairs within each register, plus links from one register to the next.

    Every qubit of a register is linked to the first qubit of the next register
    (split: each ampacity bit -> conductor a), so every bit can affect the next
    register.  With a single register (index) no links are added.
    """
    pairs = []
    for name in layout.names:
        qubits = layout.qubits(name)
        pairs.extend((i, j) for i in qubits for j in qubits if i < j)
    for this, following in zip(layout.names[:-1], layout.names[1:]):
        target = layout.qubits(following)[0]
        pairs.extend((i, target) for i in layout.qubits(this))
    return pairs