import os
import sys

import numpy as np
import re

from typing import List, Dict, Tuple, Optional
import re
from scipy.linalg import logm, expm

class GateLibrary:
    """Standard quantum gate definitions"""
    
    @staticmethod
    def I():
        """Identity gate"""
        return np.eye(2, dtype=complex)
    
    @staticmethod
    def X():
        """Pauli-X gate"""
        return np.array([[0, 1], [1, 0]], dtype=complex)
    
    @staticmethod
    def Y():
        """Pauli-Y gate"""
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    
    @staticmethod
    def Z():
        """Pauli-Z gate"""
        return np.array([[1, 0], [0, -1]], dtype=complex)
    
    @staticmethod
    def H():
        """Hadamard gate"""
        return np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    
    @staticmethod
    def S():
        """S gate (phase gate)"""
        return np.array([[1, 0], [0, 1j]], dtype=complex)
    
    @staticmethod
    def T():
        """T gate"""
        return np.array([[1, 0], [0, np.exp(1j*np.pi/4)]], dtype=complex)
    
    @staticmethod
    def Rx(theta):
        """X-rotation gate"""
        c = np.cos(theta/2)
        s = np.sin(theta/2)
        return np.array([[c, -1j*s], [-1j*s, c]], dtype=complex)
    
    @staticmethod
    def Ry(theta):
        """Y-rotation gate"""
        c = np.cos(theta/2)
        s = np.sin(theta/2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    
    @staticmethod
    def Rz(theta):
        """Z-rotation gate"""
        return np.array([[np.exp(-1j*theta/2), 0], 
                        [0, np.exp(1j*theta/2)]], dtype=complex)
    
    @staticmethod
    def U3(theta, phi, lam):
        """General single-qubit rotation"""
        return np.array([
            [np.cos(theta/2), -np.exp(1j*lam)*np.sin(theta/2)],
            [np.exp(1j*phi)*np.sin(theta/2), np.exp(1j*(phi+lam))*np.cos(theta/2)]
        ], dtype=complex)
    
    @staticmethod
    def CNOT():
        """Controlled-NOT gate"""
        return np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1],
                        [0, 0, 1, 0]], dtype=complex)
    
    @staticmethod
    def CZ():
        """Controlled-Z gate"""
        return np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, -1]], dtype=complex)
    
    @staticmethod
    def SWAP():
        """SWAP gate"""
        return np.array([[1, 0, 0, 0],
                        [0, 0, 1, 0],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1]], dtype=complex)


class QASMParser:
    """Parse QASM 2.0 format quantum circuits"""
    
    def __init__(self):
        self.gates = []
        self.qubits = []
        
    def parse(self, qasm_string: str) -> List[Dict]:
        """Parse QASM string and return list of gate operations"""
        gates = []
        lines = qasm_string.strip().split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Skip comments and empty lines
            if not line or line.startswith('//'):
                continue
                
            # Skip headers
            if line.startswith('OPENQASM') or line.startswith('include'):
                continue
                
            # Parse qubit declarations
            if line.startswith('qreg'):
                match = re.match(r'qreg\s+(\w+)\[(\d+)\]', line)
                if match:
                    name, size = match.groups()
                    self.qubits = [f"{name}[{i}]" for i in range(int(size))]
                continue
                
            # Skip classical registers
            if line.startswith('creg'):
                continue
                
            # Parse gate operations
            gate_info = self._parse_gate(line)
            if gate_info:
                gates.append(gate_info)
                
        return gates
    
    def _parse_gate(self, line: str) -> Optional[Dict]:
        """Parse a single gate operation"""
        # Remove semicolon
        line = line.rstrip(';')
        
        # Match parameterized gates: gate(params) qubits
        param_match = re.match(r'(\w+)\((.*?)\)\s+(.*)', line)
        if param_match:
            gate_name, params_str, qubits_str = param_match.groups()
            params = [float(p.strip()) for p in params_str.split(',') if p.strip()]
            qubits = [q.strip() for q in qubits_str.split(',')]
            return {
                'gate': gate_name,
                'params': params,
                'qubits': qubits
            }
        
        # Match non-parameterized gates: gate qubits
        simple_match = re.match(r'(\w+)\s+(.*)', line)
        if simple_match:
            gate_name, qubits_str = simple_match.groups()
            qubits = [q.strip() for q in qubits_str.split(',')]
            return {
                'gate': gate_name,
                'params': [],
                'qubits': qubits
            }
        
        return None


class SU4Reconstructor:
    """Reconstruct SU(4) gates from QASM decomposition"""
    
    def __init__(self):
        self.gate_lib = GateLibrary()
        
    def qasm_to_matrix(self, qasm_string: str) -> np.ndarray:
        """Convert QASM circuit to unitary matrix"""
        parser = QASMParser()
        gates = parser.parse(qasm_string)
        
        # Initialize with 4x4 identity (for 2 qubits)
        U = np.eye(4, dtype=complex)
        
        for gate_info in gates:
            gate_matrix = self._get_gate_matrix(gate_info)
            U = gate_matrix @ U
            
        return U
    
    def _get_gate_matrix(self, gate_info: Dict) -> np.ndarray:
        """Get matrix representation of a gate operation"""
        gate_name = gate_info['gate'].lower()
        params = gate_info['params']
        qubits = gate_info['qubits']
        
        # Single-qubit gates
        if gate_name in ['x', 'y', 'z', 'h', 's', 't', 'sdg', 'tdg']:
            return self._single_qubit_to_two_qubit(gate_name, qubits[0], params)
        elif gate_name in ['rx', 'ry', 'rz', 'u1', 'u2', 'u3', 'p']:
            return self._single_qubit_to_two_qubit(gate_name, qubits[0], params)
        
        # Two-qubit gates
        elif gate_name in ['cx', 'cnot']:
            return self._get_cnot_matrix(qubits)
        elif gate_name == 'cz':
            return self.gate_lib.CZ()
        elif gate_name == 'swap':
            return self.gate_lib.SWAP()
        elif gate_name == 'ch':
            return self._controlled_single_qubit('h', qubits)
        
        else:
            raise ValueError(f"Unknown gate: {gate_name}")
    
    def _single_qubit_to_two_qubit(self, gate_name: str, qubit: str, params: List[float]) -> np.ndarray:
        """Embed single-qubit gate in two-qubit space"""
        # Get single-qubit matrix
        if gate_name == 'x':
            g = self.gate_lib.X()
        elif gate_name == 'y':
            g = self.gate_lib.Y()
        elif gate_name == 'z':
            g = self.gate_lib.Z()
        elif gate_name == 'h':
            g = self.gate_lib.H()
        elif gate_name == 's':
            g = self.gate_lib.S()
        elif gate_name == 't':
            g = self.gate_lib.T()
        elif gate_name == 'sdg':
            g = self.gate_lib.S().conj().T
        elif gate_name == 'tdg':
            g = self.gate_lib.T().conj().T
        elif gate_name == 'rx':
            g = self.gate_lib.Rx(params[0])
        elif gate_name == 'ry':
            g = self.gate_lib.Ry(params[0])
        elif gate_name == 'rz' or gate_name == 'u1' or gate_name == 'p':
            g = self.gate_lib.Rz(params[0])
        elif gate_name == 'u3':
            g = self.gate_lib.U3(params[0], params[1], params[2])
        else:
            raise ValueError(f"Unknown single-qubit gate: {gate_name}")
        
        # Determine which qubit (0 or 1)
        qubit_idx = 0 if '[0]' in qubit else 1
        
        # Embed in two-qubit space
        if qubit_idx == 0:
            return np.kron(g, self.gate_lib.I())
        else:
            return np.kron(self.gate_lib.I(), g)
    
    def _get_cnot_matrix(self, qubits: List[str]) -> np.ndarray:
        """Get CNOT matrix with proper qubit ordering"""
        control_idx = 0 if '[0]' in qubits[0] else 1
        target_idx = 0 if '[0]' in qubits[1] else 1
        
        if control_idx == 0 and target_idx == 1:
            # Standard CNOT
            return self.gate_lib.CNOT()
        elif control_idx == 1 and target_idx == 0:
            # Reversed CNOT
            return np.array([[1, 0, 0, 0],
                           [0, 0, 0, 1],
                           [0, 0, 1, 0],
                           [0, 1, 0, 0]], dtype=complex)
        else:
            raise ValueError(f"Invalid CNOT qubits: {qubits}")
    
    def _controlled_single_qubit(self, gate_name: str, qubits: List[str]) -> np.ndarray:
        """Create controlled version of single-qubit gate"""
        if gate_name == 'h':
            g = self.gate_lib.H()
        else:
            raise ValueError(f"Controlled-{gate_name} not implemented")
        
        # Build controlled gate
        control_idx = 0 if '[0]' in qubits[0] else 1
        target_idx = 0 if '[0]' in qubits[1] else 1
        
        if control_idx == 0 and target_idx == 1:
            # Control on q0, target on q1
            return np.block([[np.eye(2), np.zeros((2, 2))],
                           [np.zeros((2, 2)), g]])
        else:
            # Control on q1, target on q0
            return np.block([[np.eye(2), np.zeros((2, 2))],
                           [np.zeros((2, 2)), np.kron(g, np.eye(1))]])


class KAKDecomposition:
    """Cartan (KAK) decomposition for SU(4) gates"""
    
    @staticmethod
    def magic_basis() -> np.ndarray:
        """Magic basis transformation matrix"""
        return np.array([[1, 0, 0, 1j],
                        [0, 1j, 1, 0],
                        [0, 1j, -1, 0],
                        [1, 0, 0, -1j]], dtype=complex) / np.sqrt(2)
    
    @staticmethod
    def to_magic_basis(U: np.ndarray) -> np.ndarray:
        """Transform to magic basis"""
        M = KAKDecomposition.magic_basis()
        return M.conj().T @ U @ M
    
    @staticmethod
    def extract_canonical_coordinates(U: np.ndarray) -> Tuple[float, float, float]:
        """
        Extract canonical coordinates (α, β, γ) from SU(4) matrix.
        These represent the interaction strengths in the KAK decomposition.
        """
        # Transform to magic basis
        U_magic = KAKDecomposition.to_magic_basis(U)
        
        # Find the diagonal part through SVD-like decomposition
        # U_magic = K1 @ D @ K2, where D is diagonal in magic basis
        
        # Method 1: Using matrix logarithm
        try:
            # Get the Hermitian part
            H = -1j * logm(U_magic)
            
            # Extract eigenvalues
            eigvals = np.linalg.eigvals(H)
            eigvals = np.sort(np.real(eigvals))
            
            # Canonical coordinates (in units of π)
            alpha = (eigvals[3] - eigvals[0]) / 2
            beta = (eigvals[2] - eigvals[1]) / 2
            gamma = (eigvals[3] + eigvals[0] - eigvals[2] - eigvals[1]) / 2
            
        except:
            # Fallback: Direct eigendecomposition
            eigvals, _ = np.linalg.eig(U_magic)
            phases = np.angle(eigvals)
            phases = np.sort(phases)
            
            alpha = (phases[3] - phases[0]) / 2
            beta = (phases[2] - phases[1]) / 2
            gamma = (phases[3] + phases[0] - phases[2] - phases[1]) / 2
        
        # Normalize to [0, π/2] range
        alpha = np.abs(alpha) % (np.pi/2)
        beta = np.abs(beta) % (np.pi/2)
        gamma = np.abs(gamma) % (np.pi/2)
        
        return alpha, beta, gamma
    
    @staticmethod
    def decompose(U: np.ndarray) -> Dict:
        """
        Full KAK decomposition of SU(4) matrix.
        Returns dictionary with canonical coordinates and local operations.
        """
        # Get canonical coordinates
        alpha, beta, gamma = KAKDecomposition.extract_canonical_coordinates(U)
        
        # Build canonical gate
        can_gate = KAKDecomposition.canonical_gate(alpha, beta, gamma)
        
        # Find local operations: U = (A1 ⊗ A2) @ can_gate @ (B1 ⊗ B2)
        # This requires solving for the single-qubit gates
        
        # Transform to magic basis
        U_magic = KAKDecomposition.to_magic_basis(U)
        can_magic = KAKDecomposition.to_magic_basis(can_gate)
        
        # The remaining transformation after removing canonical part
        remaining = U_magic @ can_magic.conj().T
        
        # Extract single-qubit operations (simplified)
        # In practice, this requires more sophisticated decomposition
        A = remaining[:2, :2]
        B = remaining[2:, 2:]
        
        return {
            'canonical_coordinates': (alpha, beta, gamma),
            'canonical_gate': can_gate,
            'local_before': remaining,  # (A1 ⊗ A2)
            'local_after': np.eye(4),   # (B1 ⊗ B2) - simplified
            'reconstructed': U
        }
    
    @staticmethod
    def canonical_gate(alpha: float, beta: float, gamma: float) -> np.ndarray:
        """
        Build canonical gate from coordinates.
        exp(i(α XX + β YY + γ ZZ))
        """
        # Pauli matrices
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        
        # Two-qubit Pauli products
        XX = np.kron(X, X)
        YY = np.kron(Y, Y)
        ZZ = np.kron(Z, Z)
        
        # Canonical Hamiltonian
        H = alpha * XX + beta * YY + gamma * ZZ
        
        # Canonical gate
        return expm(1j * H)


class SU4Analyzer:
    """Analyze and verify SU(4) gates"""
    
    @staticmethod
    def is_unitary(U: np.ndarray, tol: float = 1e-10) -> bool:
        """Check if matrix is unitary"""
        I = np.eye(U.shape[0], dtype=complex)
        return np.allclose(U @ U.conj().T, I, atol=tol)
    
    @staticmethod
    def is_su4(U: np.ndarray, tol: float = 1e-10) -> bool:
        """Check if matrix is in SU(4)"""
        if U.shape != (4, 4):
            return False
        if not SU4Analyzer.is_unitary(U, tol):
            return False
        # Check determinant = 1
        det = np.linalg.det(U)
        return np.abs(det - 1) < tol
    
    @staticmethod
    def gate_fidelity(U1: np.ndarray, U2: np.ndarray) -> float:
        """
        Calculate gate fidelity between two unitary matrices.
        Returns value between 0 and 1 (1 = identical up to global phase).
        """
        # Process fidelity
        F = np.abs(np.trace(U1.conj().T @ U2)) / U1.shape[0]
        return F
    
    @staticmethod
    def entangling_power(U: np.ndarray) -> float:
        """
        Calculate entangling power of a two-qubit gate.
        Returns value between 0 (no entanglement) and 1 (maximally entangling).
        """
        # Get canonical coordinates
        alpha, beta, gamma = KAKDecomposition.extract_canonical_coordinates(U)
        
        # Entangling power formula (simplified)
        # Maximum when α = β = γ = π/4
        ep = 4 * np.sin(2*alpha) * np.sin(2*beta) * np.sin(2*gamma)
        return np.abs(ep)
    
    @staticmethod
    def print_analysis(U: np.ndarray, name: str = "Gate"):
        """Print comprehensive analysis of the gate"""
        print(f"\n{'='*50}")
        print(f"Analysis of {name}")
        print(f"{'='*50}")
        
        # Basic properties
        print(f"Shape: {U.shape}")
        print(f"Is unitary: {SU4Analyzer.is_unitary(U)}")
        print(f"Is SU(4): {SU4Analyzer.is_su4(U)}")
        print(f"Determinant: {np.linalg.det(U):.6f}")
        
        # Canonical coordinates
        alpha, beta, gamma = KAKDecomposition.extract_canonical_coordinates(U)
        print(f"\nCanonical coordinates (in units of rad):")
        print(f"  α = {alpha:.6f} ({alpha/np.pi:.4f}π)")
        print(f"  β = {beta:.6f} ({beta/np.pi:.4f}π)")
        print(f"  γ = {gamma:.6f} ({gamma/np.pi:.4f}π)")
        
        # Entangling power
        ep = SU4Analyzer.entangling_power(U)
        print(f"\nEntangling power: {ep:.6f}")
        
        # Gate classification
        if np.abs(alpha) < 1e-6 and np.abs(beta) < 1e-6 and np.abs(gamma) < 1e-6:
            print("Gate type: Local (separable)")
        elif np.abs(alpha - np.pi/4) < 1e-3 and beta < 1e-6 and gamma < 1e-6:
            print("Gate type: CNOT-equivalent")
        elif np.abs(alpha - np.pi/4) < 1e-3 and np.abs(beta - np.pi/4) < 1e-3:
            print("Gate type: SWAP-equivalent")
        else:
            print("Gate type: General entangling")

def get_gate_qubit_index(gate_line: str) -> list[int]:
    """Extract the qubit indices from a gate line."""
    # find qubit index by regex. q[1] or q[0],q[1]

    qubit_regex = r'q\[(\d+)\]'
    matches = re.findall(qubit_regex, gate_line)
    if not matches:
        raise ValueError(f"Cannot find qubit indices in gate line: {gate_line}")
    qubits = [int(match) for match in matches]

    return qubits

def determine_gate_decompsed_length(gate_lines: list[str]) -> int:
    """Determine the length of the gate decomposition based on the gate lines."""
    qubit_index_1 = None
    qubit_index_2 = None

    decomposed_length = 0
    for line in gate_lines:
        gate_qubit_idxs = get_gate_qubit_index(line)
        for idx in gate_qubit_idxs:
            if qubit_index_1 is None:
                qubit_index_1 = idx
            elif qubit_index_2 is None and idx != qubit_index_1:
                qubit_index_2 = idx
        
        end_of_current_gate = False
        for idx in gate_qubit_idxs:
            if qubit_index_1 is not None and qubit_index_2 is not None and idx not in (qubit_index_1, qubit_index_2):
                end_of_current_gate = True
                break
        if end_of_current_gate:
            break
        decomposed_length += 1

    return decomposed_length

def split_qasm(qasm: str) -> List[tuple[str, list[int]]]:
    """Split a QASM string into individual lines."""
    qasm_line = qasm.strip().splitlines()

    gate_start_idx = next((i for i, line in enumerate(qasm_line) if line.strip().startswith("creg")), None) + 2

    gate_lines = qasm_line[gate_start_idx:]

    # if last line is measurement, remove it
    if gate_lines and gate_lines[-1].strip().startswith("measure"):
        gate_lines.pop()

    gate_decomposed_length = determine_gate_decompsed_length(gate_lines)

    # split the gate lines into individual gates
    grouped_by_gates = None
    if gate_decomposed_length > 0:
        qasm_lines = []
        for i in range(0, len(gate_lines), gate_decomposed_length):
            qasm_lines.append("\n".join(gate_lines[i:i + gate_decomposed_length]))
        grouped_by_gates = qasm_lines
    else:
        grouped_by_gates = gate_lines

    # reindex gates to q[0] and q[1]
    reindexed_gates = []
    for gate in grouped_by_gates:
        gate_qubit_idxs = get_gate_qubit_index(gate)
        gate_qubit_idxs = sorted(list(set(gate_qubit_idxs)))  # remove duplicates
        if len(gate_qubit_idxs) != 2:
            raise ValueError(f"Expected 2 qubits in gate line: {gate}")
        # replace q[gate_qubit_idxs[0]] with q[0] and q[gate_qubit_idxs[1]] with q[1]
        reindexed_gate = gate
        reindexed_gate = re.sub(r'q\[\d+\]', lambda m: f'q[{gate_qubit_idxs.index(int(m.group(0)[2:-1]))}]', reindexed_gate)
        reindexed_gate = reindexed_gate.replace('q[0]', 'q[0]')
        reindexed_gate = reindexed_gate.replace('q[1]', 'q[1]')
        
        reindexed_gates.append((reindexed_gate, gate_qubit_idxs))


    qasm_header = """
OPENQASM 2.0;
include "qelib1.inc";

qreg q[2];

"""
    return [(qasm_header + reindexed_gate, gate) for reindexed_gate, gate in reindexed_gates]


def recover_circuit(qasm: str):
    splitted_qasm_tuple, qubit_idxs_tuple = zip(*split_qasm(qasm))
    splitted_qasm = list(splitted_qasm_tuple)
    qubit_idxs = list(qubit_idxs_tuple)

    reconstructor = SU4Reconstructor()

    recovered_gates = [reconstructor.qasm_to_matrix(gate) for gate in splitted_qasm]

    reversed_idx = None

    for idx in range(len(qubit_idxs) - 1):
        q1, _ = qubit_idxs[idx]
        next_q1, _ = qubit_idxs[idx + 1]
        if next_q1 <= q1 and next_q1 != 0 and next_q1 != 1:
            reversed_idx = idx + 1
            break

    recovered_result = {
        'rqc': recovered_gates[0:reversed_idx],
        'pqc': recovered_gates[reversed_idx:][::-1],
        'rqc_qubit_idxs': qubit_idxs[0:reversed_idx],
        'pqc_qubit_idxs': qubit_idxs[reversed_idx:][::-1],
    }

    return recovered_result

if __name__ == "__main__":
    qasm_file = sys.argv[1] if len(sys.argv) > 1 else "sample_circuits/peaked_circuit/peaked_circuit_diff=2.500_PUBLIC_98054206.qasm"

    if not os.path.exists(qasm_file):
        print(f"QASM file '{qasm_file}' does not exist.")
        sys.exit(1)

    qasm = open(qasm_file, "r").read()

    recovered_result = recover_circuit(qasm)

    print(recovered_result)

    # pickle.dump(recovered_result, open("recovered_circuit_38_cnots_2.pickle", "wb"))