"""Discrete Time Crystal (DTC) Simulation Utilities.

Provides core simulation and analysis helpers for constructing and studying
discrete time crystal circuits on 1D and 2D qubit lattices using Google Cirq.
Includes a custom noise model, a noisy circuit simulator, and per-qubit
polarization extraction with optional autocorrelation.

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


class MyNoiseModel(cirq.NoiseModel):
    """Combined depolarizing, phase-damping, and amplitude-damping noise model.

    Applies three independent noise channels after every gate operation,
    modelling realistic single- and multi-qubit error processes on
    superconducting hardware.

    Args:
        depolarizing_error_rate: Probability of a depolarizing error per gate.
        phase_damping_error_rate: Probability of a phase-damping error per gate.
        amplitude_damping_error_rate: Probability of an amplitude-damping error
            per gate.
    """

    def __init__(self, depolarizing_error_rate, phase_damping_error_rate, amplitude_damping_error_rate):
        self._depolarizing_error_rate = depolarizing_error_rate
        self._phase_damping_error_rate = phase_damping_error_rate
        self._amplitude_damping_error_rate = amplitude_damping_error_rate

    def noisy_operation(self, op):
        """Return the original operation followed by all three noise channels.

        Args:
            op: The ideal ``cirq.Operation`` to wrap with noise.

        Returns:
            A list containing the original operation and the depolarizing,
            phase-damping, and amplitude-damping channels applied to the
            same qubits.
        """
        n_qubits = len(op.qubits)
        depolarize_channel = cirq.depolarize(self._depolarizing_error_rate, n_qubits=n_qubits)
        phase_damping_channel = cirq.phase_damp(self._phase_damping_error_rate).on_each(op.qubits)
        amplitude_damping_channel = cirq.amplitude_damp(self._amplitude_damping_error_rate).on_each(op.qubits)
        return [op, depolarize_channel.on(*op.qubits), phase_damping_channel, amplitude_damping_channel]


def simulate_dtc_circuit_list(
    circuit_list: Sequence[cirq.Circuit],
    noise_md: cirq.NoiseModel,
) -> np.ndarray:
    """Simulate a sequence of progressively longer circuits under noise.

    Each circuit in *circuit_list* is assumed to be a prefix of the final
    (longest) circuit. The noisy simulator steps through the longest circuit
    moment-by-moment and records the probability distribution whenever the
    number of moments processed equals the length of one of the circuits.

    Args:
        circuit_list: Ordered sequence of ``cirq.Circuit`` objects where each
            successive circuit contains one more Floquet cycle than the last.
        noise_md: A ``cirq.NoiseModel`` to apply during simulation (e.g.
            ``MyNoiseModel``).

    Returns:
        A ``np.ndarray`` of shape ``(len(circuit_list), 2**num_qubits)``
        containing the probability distribution at each cycle boundary.
    """
    simulator = cirq.Simulator(noise=noise_md)
    circuit_positions = {len(c) - 1 for c in circuit_list}
    circuit = circuit_list[-1]

    probabilities = []
    for k, step in enumerate(
        simulator.simulate_moment_steps(circuit=circuit)
    ):
        if k in circuit_positions:
            probabilities.append(np.abs(step.state_vector()) ** 2)

    return np.asarray(probabilities)


def get_polarizations(
    probabilities: np.ndarray,
    num_qubits: int,
    initial_states: np.ndarray = None,
) -> np.ndarray:
    """Compute per-qubit polarizations from a probability distribution.

    A polarization value of +1 (-1) means the qubit is entirely in the
    |0> (|1>) state. When *initial_states* is provided the polarization is
    autocorrelated so that it is measured relative to each qubit's initial
    configuration.

    Args:
        probabilities: Array of shape ``(:, cycles, 2**num_qubits)`` giving the
            probability of each computational-basis state at every Floquet
            cycle.
        num_qubits: Number of qubits in the circuit.
        initial_states: Optional array of shape ``(:, num_qubits)`` with entries
            in {0, 1}. If supplied, polarizations are flipped so that they
            are relative to the initial state of each qubit.

    Returns:
        Array of shape ``(:, cycles, num_qubits)`` with polarization values in
        the range [-1, 1].
    """
    polarizations = []
    for qubit_index in range(num_qubits):
        # Identify basis-state indices where this qubit is in the |0> state.
        shift_by = num_qubits - qubit_index - 1
        state_vector_indices = [
            i for i in range(2**num_qubits) if not (i >> shift_by) % 2
        ]

        # Marginal probability of |0>, rescaled to [-1, 1].
        polarization = (
            2.0
            * np.sum(
                probabilities.take(indices=state_vector_indices, axis=-1),
                axis=-1,
            )
            - 1.0
        )
        polarizations.append(polarization)

    # Stack qubit axis and move it to the last dimension.
    polarizations = np.moveaxis(np.asarray(polarizations), 0, -1)

    # Autocorrelate with initial states when provided.
    if initial_states is not None:
        initial_states = 1 - 2.0 * initial_states
        polarizations = initial_states * polarizations

    return polarizations
