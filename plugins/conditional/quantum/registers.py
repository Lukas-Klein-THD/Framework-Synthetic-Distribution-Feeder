"""
Registers and their layout on the qubits of one circuit.

A register is a named group of qubits ("ampacity", "phase", later "parent",
"child_1", ...).  A :class:`Layout` places the registers one after another on
the circuit's qubits, in the order given, exactly as Qiskit numbers the qubits
of ``QuantumCircuit(*quantum_registers)``.

The circuit's output is one joint distribution over all 2**n basis states.
:meth:`Layout.join` and :meth:`Layout.split` convert between a basis-state
index and one value per register.  They are the only place that knows Qiskit's
bit order: bit q of a basis-state index is qubit q, and bit k of a register's
value sits on that register's k-th qubit.

Example, ampacity on qubits 0-4 and phase on qubits 5-7:

    index 227 = 0b111_00011  ->  {"ampacity": 3, "phase": 7}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Register:
    """A named group of qubits."""
    name: str
    n_qubits: int


class Layout:
    """Registers placed one after another on the qubits of one circuit."""

    def __init__(self, registers: Sequence[Register]):
        self.registers = tuple(registers)
        self.names = tuple(reg.name for reg in self.registers)
        if not self.registers:
            raise ValueError("a layout needs at least one register")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"register names must be unique, got {self.names}")
        for reg in self.registers:
            if reg.n_qubits < 1:
                raise ValueError(f"register {reg.name!r} needs at least one qubit")

        self.sizes = {reg.name: reg.n_qubits for reg in self.registers}
        self.offsets = {}
        start = 0
        for reg in self.registers:
            self.offsets[reg.name] = start
            start += reg.n_qubits
        self.n_qubits = start

    def __repr__(self) -> str:
        parts = ", ".join(f"{name}={self.qubits(name)}" for name in self.names)
        return f"Layout({parts})"

    # ── qubits ───────────────────────────────────────────────────────────────
    def qubits(self, name: str) -> tuple[int, ...]:
        """Qubit indices of one register."""
        start = self.offsets[name]
        return tuple(range(start, start + self.sizes[name]))

    def register_of(self, qubit: int) -> str:
        """Name of the register that holds ``qubit``."""
        for name in self.names:
            if self.offsets[name] <= qubit < self.offsets[name] + self.sizes[name]:
                return name
        raise IndexError(f"qubit {qubit} is outside the layout's {self.n_qubits} qubits")

    # ── basis-state index <-> one value per register ─────────────────────────
    def join(self, values: Mapping[str, object]):
        """One basis-state index from one value per register.

        ``values`` maps every register name to an int or an integer array (all
        arrays of the same shape); the result has that shape.
        """
        missing = set(self.names) - set(values)
        if missing:
            raise KeyError(f"no value for register(s) {sorted(missing)}")
        index = 0
        for name in self.names:
            v = np.asarray(values[name], dtype=np.int64)
            if np.any((v < 0) | (v >= (1 << self.sizes[name]))):
                raise ValueError(f"register {name!r} has {self.sizes[name]} qubits, "
                                 f"so its values must be in 0..{(1 << self.sizes[name]) - 1}")
            index = index + (v << self.offsets[name])
        return index

    def split(self, index) -> dict[str, np.ndarray]:
        """One value per register from a basis-state index (int or integer array).

        For each register: shift its qubits down to bit 0, then keep only its
        own bits.
        """
        i = np.asarray(index, dtype=np.int64)
        if np.any((i < 0) | (i >= (1 << self.n_qubits))):
            raise ValueError(f"basis-state indices must be in 0..{(1 << self.n_qubits) - 1}")
        return {name: (i >> self.offsets[name]) & ((1 << self.sizes[name]) - 1)
                for name in self.names}
