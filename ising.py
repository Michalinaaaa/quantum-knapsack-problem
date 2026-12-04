
import numpy as np


def qubo_to_ising(qubo):
 
    hamiltonian, offset = qubo.to_ising()

    return hamiltonian, float(offset)


def bitstring_to_solution(bitstring):
  
    if not bitstring or any(bit not in "01" for bit in bitstring):
        raise ValueError("Invalid binary bitstring.")

    return np.array(
        [int(bit) for bit in reversed(bitstring)],
        dtype=int
    )
