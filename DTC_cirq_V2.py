"""Discrete Time Crystal Circuit Builders (V2).

Constructs 1D and 2D Floquet DTC circuits using Google Cirq. Each Floquet
cycle consists of:

1. An initial-state preparation layer (Y gates on every qubit).
2. A global single-qubit rotation layer (PhasedXZGate).
3. Two-qubit coupling layers using PhasedFSimGate, applied in even/odd
   sublattice patterns (1D) or on a 2D square lattice with alternating
   coupling directions.

The module also contains a default noise model and example parameter
configuration at the bottom.

References:
    - Mi et al., "Time-crystalline eigenstate order on a quantum processor",
      Nature 601, 531-536 (2022).
"""

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import colors
from matplotlib.animation import FuncAnimation
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from IPython import display
from typing import Sequence, Tuple, List, Iterator
import cirq
from cirq import Y, PhasedXZGate
import cirq.ops.fsim_gate as FSIM
import cirq_google, qsimcirq
from scipy.interpolate import interp1d
from DTC_UTIL import *


# ---------------------------------------------------------------------------
# 1D DTC Circuit
# ---------------------------------------------------------------------------

def DTC_Circuit_list(
    qubits,
    cycles: int,
    g_value: float,
    theta: float,
    phi: float,
    alpha: float,
    beta: float,
    local_fields: float,
) -> List[cirq.Circuit]:
    """Build a list of 1D Floquet DTC circuits with increasing cycle count.

    Constructs a single Floquet cycle for a 1D chain of qubits consisting of:

    1. **Initial-state preparation** — Y gate on every qubit.
    2. **Global rotation** — ``PhasedXZGate`` with x-exponent *g_value*
       and z-exponent *local_fields*.
    3. **Two-qubit coupling** — ``PhasedFSimGate`` applied in alternating
       even/odd pairs along the chain.

    The cycle is repeated *cycles* times, and a snapshot circuit is stored
    after each repetition.

    Args:
        qubits: 1D sequence of ``cirq.Qid`` (e.g. ``cirq.LineQubit``).
        cycles: Number of Floquet cycles to simulate.
        g_value: Rotation imperfection parameter (x-exponent of PhasedXZGate).
        theta: ISWAP-like interaction angle for the PhasedFSimGate.
        phi: CPHASE-like interaction angle for the PhasedFSimGate.
        alpha: Pre-rotation Rz angle for each qubit in the PhasedFSimGate.
        beta: Post-rotation Rz angle for each qubit in the PhasedFSimGate.
        local_fields: Local field disorder strength (z-exponent of
            PhasedXZGate), scaled and shifted by pi.

    Returns:
        A list of ``cirq.Circuit`` objects (one per cycle plus the initial
        state).
    """
    circuit = cirq.Circuit()

    # --- Initial-state preparation: Y gate on every qubit ---
    initial_operations = []
    for index, qubit in enumerate(qubits):
        initial_operations.append(Y(qubit))
    initial_operations = cirq.Moment(initial_operations)

    # --- Single-qubit rotation layer (PhasedXZGate) ---
    sequence_operations = []
    for index, qubit in enumerate(qubits):
        sequence_operations.append(
            cirq.PhasedXZGate(
                x_exponent=g_value,
                axis_phase_exponent=0.0,
                z_exponent=local_fields,
            )(qubit)
        )
    u_cycle = [cirq.Moment(sequence_operations)]

    # --- Two-qubit coupling layers (PhasedFSimGate) ---
    even_qubit_moment = []
    odd_qubit_moment = []
    for index, (qubit, next_qubit) in enumerate(zip(qubits, qubits[1:])):
        coupling_gate = cirq.ops.PhasedFSimGate.from_fsim_rz(
            theta=theta,
            phi=phi,
            rz_angles_before=(alpha, alpha),
            rz_angles_after=(beta, beta),
        )

        # Alternate even/odd pairs so that no qubit is coupled twice
        # in the same moment.
        if index % 2:
            even_qubit_moment.append(coupling_gate.on(qubit, next_qubit))
        else:
            odd_qubit_moment.append(coupling_gate.on(qubit, next_qubit))

    u_cycle.append(cirq.Moment(even_qubit_moment))
    u_cycle.append(cirq.Moment(odd_qubit_moment))

    # --- Assemble progressive circuit list ---
    circuit_list = []
    total_circuit = cirq.Circuit(initial_operations)
    circuit_list.append(total_circuit.copy())
    for _ in range(cycles):
        for moment in u_cycle:
            total_circuit.append(moment)
        circuit_list.append(total_circuit.copy())

    return circuit_list


# ---------------------------------------------------------------------------
# 2D DTC Circuit
# ---------------------------------------------------------------------------

def DTC_Circuit_list_2D(
    sq: int,
    qubits,
    cycles: int,
    g_value: float,
    theta: float,
    phi: float,
    alpha: float,
    beta: float,
    local_fields: float,
) -> List[cirq.Circuit]:
    """Build a list of 2D Floquet DTC circuits with increasing cycle count.

    Constructs a single Floquet cycle for a 2D square lattice of qubits
    consisting of:

    1. **Initial-state preparation** — Y gate on every qubit.
    2. **Global rotation** — ``PhasedXZGate`` with x-exponent *g_value*
       and z-exponent *local_fields*.
    3. **Two-qubit coupling** — ``PhasedFSimGate`` applied on a checkerboard
       sublattice pattern. Odd-indexed sites couple to their right, lower,
       and diagonal neighbours; even-indexed sites couple similarly.

    The cycle is repeated *cycles* times, and a snapshot circuit is stored
    after each repetition.

    Args:
        sq: Side length of the square qubit lattice.
        qubits: 2D array of ``cirq.GridQubit`` with shape ``(sq, sq)``.
        cycles: Number of Floquet cycles to simulate.
        g_value: Rotation imperfection parameter (x-exponent of PhasedXZGate).
        theta: ISWAP-like interaction angle for the PhasedFSimGate.
        phi: CPHASE-like interaction angle for the PhasedFSimGate.
        alpha: Pre-rotation Rz angle for each qubit in the PhasedFSimGate.
        beta: Post-rotation Rz angle for each qubit in the PhasedFSimGate.
        local_fields: Local field disorder strength (z-exponent of
            PhasedXZGate), scaled and shifted by pi.

    Returns:
        A list of ``cirq.Circuit`` objects (one per cycle plus the initial
        state).
    """
    circuit = cirq.Circuit()

    # --- Initial-state preparation: Y gate on every qubit ---
    initial_operations = []
    for index, qubit in enumerate(qubits):
        initial_operations.append(Y(qubit))
    initial_operations = cirq.Moment(initial_operations)

    # --- Single-qubit rotation layer (PhasedXZGate) ---
    sequence_operations = []
    for index, qubit in enumerate(qubits):
        sequence_operations.append(
            cirq.PhasedXZGate(
                x_exponent=g_value,
                axis_phase_exponent=0.0,
                z_exponent=local_fields,
            )(qubit)
        )
    u_cycle = [cirq.Moment(sequence_operations)]

    # --- Two-qubit coupling layers (PhasedFSimGate) ---
    even_qubit_moment = []
    odd_qubit_moment = []

    # Odd-indexed sublattice: couple to right, lower, and diagonal neighbours.
    for i in range(0, sq - 1, 2):
        for j in range(0, sq - 1, 2):
            coupling_gate = cirq.ops.PhasedFSimGate.from_fsim_rz(
                theta=theta,
                phi=phi,
                rz_angles_before=(alpha, alpha),
                rz_angles_after=(beta, beta),
            )
            # Coupling to the qubit in the next row, same column
            u_cycle.append(cirq.Moment(coupling_gate.on(qubits[i], qubits[sq * (i + 1) + j])))
            # Coupling to the qubit in the next row, next column
            u_cycle.append(cirq.Moment(coupling_gate.on(qubits[i], qubits[sq * (i + 1) + j + 1])))
            # Coupling to the qubit in the same row, next column
            u_cycle.append(cirq.Moment(coupling_gate.on(qubits[i], qubits[sq * i + j + 1])))

    # Even-indexed sublattice: couple to right, lower, and diagonal neighbours.
    for i in range(1, sq - 1, 2):
        for j in range(1, sq - 1, 2):
            coupling_gate = cirq.ops.PhasedFSimGate.from_fsim_rz(
                theta=theta,
                phi=phi,
                rz_angles_before=(alpha, alpha),
                rz_angles_after=(beta, beta),
            )
            # Coupling to the qubit in the next row, same column
            u_cycle.append(cirq.Moment(coupling_gate.on(qubits[i], qubits[sq * (i + 1) + j])))
            # Coupling to the qubit in the next row, next column
            u_cycle.append(cirq.Moment(coupling_gate.on(qubits[i], qubits[sq * (i + 1) + j + 1])))
            # Coupling to the qubit in the same row, next column
            u_cycle.append(cirq.Moment(coupling_gate.on(qubits[i], qubits[sq * i + j + 1])))

    # --- Assemble progressive circuit list ---
    circuit_list = []
    total_circuit = cirq.Circuit(initial_operations)
    circuit_list.append(total_circuit.copy())
    for _ in range(cycles):
        for moment in u_cycle:
            total_circuit.append(moment)
        circuit_list.append(total_circuit.copy())

    return circuit_list


# ---------------------------------------------------------------------------
# Default noise model and example parameters
# ---------------------------------------------------------------------------

# Zero-noise model by default; override rates for noisy simulations.
depolarizing_error_rate = 0.00
phase_damping_error_rate = 0.00
amplitude_damping_error_rate = 0.00
my_noise_model = MyNoiseModel(depolarizing_error_rate, phase_damping_error_rate, amplitude_damping_error_rate)

# Example lattice configuration (4x4 grid, matching the Google paper).
sq = 4
N_QUBITS = sq ** 2

# 1D and 2D qubit registers.
qubits = cirq.LineQubit.range(N_QUBITS)
qubits = cirq.GridQubit.square(sq)
num_cycles = 50

# Disorder and imperfection parameters.
D = 0.001       # Local field disorder strength
G = 0.9         # Rotation imperfection (pi-pulse imperfection)

# Example: build 2D and 1D Floquet circuit lists with pi-pulse coupling.
floq_circuit = DTC_Circuit_list_2D(
    sq,
    qubits,
    cycles=num_cycles,
    g_value=G,
    theta=1 * np.pi,
    phi=1 * np.pi,
    alpha=1 * np.pi,
    beta=1 * np.pi,
    local_fields=D,
)

floq_circuit = DTC_Circuit_list(
    qubits,
    cycles=num_cycles,
    g_value=G,
    theta=1 * np.pi,
    phi=1 * np.pi,
    alpha=1 * np.pi,
    beta=1 * np.pi,
    local_fields=D,
)
