import time

import numpy as np
import pennylane as qml
from pennylane import qchem

from divi.backends import ParallelSimulator
from divi.qprog.workflows import MoleculeTransformer, VQEHyperparameterSweep
from divi.qprog import HartreeFockAnsatz, UCCSDAnsatz, GenericLayerAnsatz, VQE
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

# Function to find the optimal bond length for the H2 molecule by minimizing energy
# This function uses a VQE (Variational Quantum Eigensolver) approach with a hyperparameter sweep
# to iteratively refine the bond length within a given range until the energy converges within a tolerance.
#
# Parameters:
# - bottom_limit (float): The lower bound of the bond length range (in bohr).
# - upper_limit (float): The upper bound of the bond length range (in bohr).
# - num_points (int): The number of bond lengths to evaluate within the range.
# - tolerance (float): The convergence criterion for the energy difference.
#
# Outputs:
# - Prints the optimal bond length, minimum energy achieved, total qubits used, and time taken.
def find_optimum_bond_length(bottom_limit, upper_limit, num_points, tolerance):

    lowest_energy = 0

    # Define the initial H2 molecule with a bond length of 1.0 bohr
    starting_h2 = qml.qchem.Molecule(
        symbols = ["H", "H"],
        coordinates = np.array([(0, 0, 0), (0, 0, 1.0)]),
        unit="bohr"
    )

    optimizer = ScipyOptimizer(method=ScipyMethod.L_BFGS_B)

    while True:

        # Generate a range of bond lengths to evaluate
        bond_lengths = np.linspace(bottom_limit, upper_limit, num_points)

        # Create a molecule transformer to modify the bond lengths
        transformer = MoleculeTransformer(base_molecule=starting_h2, bond_modifiers=bond_lengths)

        # Define the VQE problem with the transformer and optimizer
        vqe_problem = VQEHyperparameterSweep(
            molecule_transformer=transformer,
            ansatze=[HartreeFockAnsatz()],
            n_layers=1,
            optimizer=optimizer,
            max_iterations=50,
            backend=ParallelSimulator()
        )

        vqe_problem.create_programs()
        vqe_problem.run(blocking=True)
        vqe_problem.aggregate_results()

        energy_values = []

        # Collect energy values for each bond length
        for program in vqe_problem._programs:
            bond_length = program[1]
            vqe = vqe_problem._programs[program]

            energy_values.append(vqe._best_loss)

        lowest_energy = min(energy_values)
        lowest_energy_index = energy_values.index(lowest_energy)

        if int(lowest_energy_index) == 0:
            bottom_limit = bond_lengths[0]
            upper_limit = bond_lengths[1]
        elif int(lowest_energy_index) == num_points-1:
            upper_limit = bond_lengths[-1]
            bottom_limit = bond_lengths[-2]
        else:
            bottom_limit = bond_lengths[lowest_energy_index-1]
            upper_limit = bond_lengths[lowest_energy_index+1]
        

        print(lowest_energy)
        print(bond_lengths[lowest_energy_index])

        # Check if the energy difference between the first and last bond length is within the tolerance
        if np.abs(energy_values[0] - energy_values[-1]) < tolerance:
            optimal_h2 = qml.qchem.Molecule(
            symbols = ["H", "H"],
            coordinates = np.array([(0, 0, 0), (0, 0, bond_lengths[lowest_energy_index])]),
            unit="bohr")

            vqe_problem = VQE(
            molecule=optimal_h2,
            ansatz=HartreeFockAnsatz(),
            n_layers=1,
            optimizer=optimizer,
            max_iterations=50,
            backend=ParallelSimulator(),
            )

            t1 = time.time()

            vqe_problem.run()

            print(f"Optimum Bond Lenght: {bond_length} bohr:")
            print(f"Minimum Energy Achieved: {vqe_problem.best_loss:.4f} Ha")
            print(f"Total qubits in circuit: {vqe_problem.n_qubits}")
            print(f"Time taken: {round(time.time() - t1, 5)} seconds")
            break

# Function to calculate the ground state energy of the H2 molecule at a specific bond length
# This function uses a VQE approach with a reduced Hamiltonian obtained through symmetry reduction.
#
# Parameters:
# - bond_length (float): The bond length of the H2 molecule (in bohr).
#
# Outputs:
# - Prints the ground state energy, total qubits used, and time taken.
def find_ground_state_energy(bond_length):
    
    symbols = ["H", "H"]
    coordinates = np.array([(0, 0, 0), (0, 0, bond_length)])

    # Define the H2 molecule with the given bond length
    mol = qml.qchem.Molecule(
        symbols=symbols, coordinates=coordinates)
    
    # Generate the molecular Hamiltonian and apply symmetry reduction
    h_elec, qubits = qml.qchem.molecular_hamiltonian(mol)
    generators = qml.qchem.symmetry_generators(h_elec)
    paulix_ops = qml.qchem.paulix_ops(generators, qubits)
    paulix_sector = qml.qchem.optimal_sector(h_elec, generators, mol.n_electrons)
    h_reduced = qml.qchem.taper(h_elec, generators, paulix_ops, paulix_sector)

    optimizer = ScipyOptimizer(method=ScipyMethod.L_BFGS_B)

    # Define the VQE problem with the reduced Hamiltonian
    vqe_problem = VQE(
        hamiltonian=h_reduced,
        n_electrons=mol.n_electrons,
        ansatz=GenericLayerAnsatz(gate_sequence=[qml.RY]),
        n_layers=1,
        optimizer=optimizer,
        max_iterations=50,
        backend=ParallelSimulator(),
    )

    t1 = time.time()

    vqe_problem.run()

    print(f"Ground State Energy at bond length {bond_length} bohr:")
    print(f"Minimum Energy Achieved: {vqe_problem.best_loss:.4f} Ha")
    print(f"Total qubits in circuit: {vqe_problem.n_qubits}")
    print(f"Time taken: {round(time.time() - t1, 5)} seconds")


find_optimum_bond_length(0.5, 2, 5, 0.0005) # Searching for optimum bond length between 0.5 bohr and 2 bohr
find_ground_state_energy(1.4) # Bond length of 1.4 bohr is approximately 0.74 angstroms which is stated in literature as the equilibrium bond length of H2