# nh3_vqe_custom_ansatz.py
import time
import numpy as np
import pennylane as qml
from pennylane import qchem

from divi.backends import ParallelSimulator
from divi.qprog import GenericLayerAnsatz, VQE
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

# --- Hackathon active-space specification (from challenge) ---
active_electrons = 8
active_orbitals = 6

# Two degenerate ammonia configurations (as provided)
nh3_config1_coords = np.array(
    [
        (0, 0, 0),        # N
        (1.01, 0, 0),     # H1
        (-0.5, 0.87, 0),  # H2
        (-0.5, -0.87, 0), # H3
    ]
)

nh3_config2_coords = np.array(
    [
        (0, 0, 0),         # N (inverted)
        (-1.01, 0, 0),     # H1
        (0.5, -0.87, 0),   # H2
        (0.5, 0.87, 0),    # H3
    ]
)


def build_molecule_and_hamiltonian(coords, symbols=["N", "H", "H", "H"],
                                   active_electrons=active_electrons,
                                   active_orbitals=active_orbitals):
    """
    Build PennyLane qchem Molecule and return the (possibly reduced) electronic Hamiltonian and
    number of qubits required for the active-space calculation.
    """
    mol = qml.qchem.Molecule(symbols=symbols, coordinates=coords)

    # Build molecular Hamiltonian using active space
    # This returns a PennyLane qubit Hamiltonian and the number of qubits
    h_elec, n_qubits = qml.qchem.molecular_hamiltonian(
        mol,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
    )

    # Try to exploit symmetries (tapering) if present
    try:
        generators = qml.qchem.symmetry_generators(h_elec)
        paulix_ops = qml.qchem.paulix_ops(generators, n_qubits)
        paulix_sector = qml.qchem.optimal_sector(h_elec, generators, mol.n_electrons)
        h_reduced = qml.qchem.taper(h_elec, generators, paulix_ops, paulix_sector)
        # h_reduced is the tapered Hamiltonian; its qubit count may be smaller:
        # try to infer the qubit count from the hamiltonian string repr if needed
        return mol, h_reduced, n_qubits
    except Exception:
        # If symmetry/tapering fails or not applicable, return the original hamiltonian
        return mol, h_elec, n_qubits


def build_custom_ansatz_from_hydrogen_solution(n_qubits, n_layers=2):
    """
    Recreate the 'hydrogen-solution' style ansatz:
    - Single-qubit RY rotations per qubit (parameterised)
    - A simple linear CNOT entangler between neighboring qubits
    Implemented via Divi's GenericLayerAnsatz (keeps consistent API with your H2 code).
    """
    gate_sequence = [qml.RY] * n_layers
    # This mirrors the minimal ansatz you used for H2:
    # - gate_sequence: single-qubit rotation (qml.RY)
    # - entangler: use qml.CNOT as entangling gate
    # - entangling_layout: linear nearest-neighbour
    ansatz = GenericLayerAnsatz(
        gate_sequence=gate_sequence,
        entangler=qml.CNOT,
        entangling_layout="linear",
    )
    return ansatz


def run_vqe_on_hamiltonian(hamiltonian, n_electrons, n_qubits, ansatz, max_iterations=200):
    """
    Construct and run a Divi VQE instance on the provided Hamiltonian using the provided ansatz.
    Returns the best energy and diagnostic info.
    """
    optimizer = ScipyOptimizer(method=ScipyMethod.L_BFGS_B)

    vqe_problem = VQE(
        hamiltonian=hamiltonian,
        n_electrons=n_electrons,
        ansatz=ansatz,
        n_layers=ansatz.n_layers if hasattr(ansatz, "n_layers") else 1,
        optimizer=optimizer,
        max_iterations=max_iterations,
        backend=ParallelSimulator(),
    )

    t0 = time.time()
    vqe_problem.run()
    t_elapsed = time.time() - t0

    result = {
        "energy": float(vqe_problem.best_loss),
        "n_qubits": vqe_problem.n_qubits,
        "time_s": t_elapsed,
        "converged": getattr(vqe_problem, "converged", True),
    }
    return result


def main():
    # Build molecules and Hamiltonians for both configurations
    mol1, h1, n_qubits1 = build_molecule_and_hamiltonian(nh3_config1_coords)
    mol2, h2, n_qubits2 = build_molecule_and_hamiltonian(nh3_config2_coords)

    # For the active-space setup they requested, the two qubit counts should match (but handle general case)
    n_qubits = max(n_qubits1, n_qubits2)

    print(f"Prepared Hamiltonians. Using active space: electrons={active_electrons}, orbitals={active_orbitals}")
    print(f"Estimated qubit counts: config1={n_qubits1}, config2={n_qubits2} -> using n_qubits={n_qubits}")

    # Build custom ansatz (same style as H2 solution)
    # Choose small number of layers first for lower depth; you can increase later to improve accuracy.
    n_layers = 2
    ansatz = build_custom_ansatz_from_hydrogen_solution(n_qubits=n_qubits, n_layers=n_layers)
    print(f"Using custom ansatz with gate_sequence=[RY], entangler=CNOT, layout=linear, layers={n_layers}")

    # Run VQE on both Hamiltonians
    print("\nRunning VQE on configuration 1...")
    try:
        res1 = run_vqe_on_hamiltonian(h1, mol1.n_electrons, n_qubits, ansatz)
    except IndexError as ie:
        # Robust handling of potential index errors seen in the original script
        print("IndexError while running VQE on config1:", ie)
        res1 = {"energy": None, "n_qubits": n_qubits1, "time_s": None, "converged": False}
    except Exception as e:
        print("Error while running VQE on config1:", e)
        res1 = {"energy": None, "n_qubits": n_qubits1, "time_s": None, "converged": False}

    print("Result 1:", res1)

    print("\nRunning VQE on configuration 2...")
    try:
        res2 = run_vqe_on_hamiltonian(h2, mol2.n_electrons, n_qubits, ansatz)
    except IndexError as ie:
        print("IndexError while running VQE on config2:", ie)
        res2 = {"energy": None, "n_qubits": n_qubits2, "time_s": None, "converged": False}
    except Exception as e:
        print("Error while running VQE on config2:", e)
        res2 = {"energy": None, "n_qubits": n_qubits2, "time_s": None, "converged": False}

    print("Result 2:", res2)

    # Compare energies if both succeeded
    if (res1["energy"] is not None) and (res2["energy"] is not None):
        diff_hartree = abs(res1["energy"] - res2["energy"])
        diff_mHa = diff_hartree * 1000  # convert Ha -> mHa
        print(f"\nEnergy difference (config1 - config2): {diff_hartree:.8f} Ha = {diff_mHa:.6f} mHa")
        if diff_mHa < 1.0:
            print("PASS: Energies are degenerate within 1 mHa.")
        else:
            print("WARNING: Energies differ by more than 1 mHa. Consider increasing ansatz expressivity or optimization budget.")
    else:
        print("\nCould not compute both energies successfully. Inspect earlier error messages.")


if __name__ == "__main__":
    main()
