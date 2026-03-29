"""
Solovay-Kitaev Algorithm — Complete Self-Contained Implementation
Based on: Dawson & Nielsen, "The Solovay-Kitaev Algorithm" (2005)

Instruction set G = {H, T, T†}
Circuit: q|0⟩ ── H ── Rz(π/8) ── Measure

Compiles Rz(π/8) into {H, T, T†} at recursion depths 0–3,
then plots operator norm distance and state fidelity vs depth.
"""

import numpy as np
from scipy.optimize import brentq
import time

# ============================================================
# 1. GATE DEFINITIONS — Instruction Set G
# ============================================================

H_gate = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
T_gate = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
Tdg_gate = np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex)

GATES = {'H': H_gate, 'T': T_gate, 'Tdg': Tdg_gate}
GATE_NAMES = ['H', 'T', 'Tdg']
INVERSE_MAP = {'H': 'H', 'T': 'Tdg', 'Tdg': 'T'}


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def operator_norm_distance(A, B):
    """d(A,B) = ||A - B|| = max singular value of (A-B)."""
    return np.max(np.linalg.svd(A - B, compute_uv=False))


def normalize_to_su2(U):
    """Project into SU(2): det(U) = 1."""
    return U * np.exp(-1j * np.angle(np.linalg.det(U)) / 2)


def rotation_about_axis(axis, angle):
    """Bloch sphere rotation: exp(i(angle/2)(n_hat . sigma))."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    nx, ny, nz = axis
    return np.cos(angle / 2) * I + 1j * np.sin(angle / 2) * (
        nx * sx + ny * sy + nz * sz
    )


# ============================================================
# 3. PREPROCESSING — Basic Approximation Lookup Table
# ============================================================

def build_basic_approximations(max_length=12):
    """
    Enumerate all non-redundant gate sequences up to max_length.
    Returns list of (unitary_matrix, gate_name_list) tuples.
    """
    print(f"Building lookup table (max length {max_length})...")
    approximations = [(np.eye(2, dtype=complex), [])]
    current_level = {(): np.eye(2, dtype=complex)}

    for length in range(1, max_length + 1):
        next_level = {}
        for seq, mat in current_level.items():
            for gname in GATE_NAMES:
                # Prune cancellations: T·T† = I, H·H = I
                if len(seq) > 0:
                    last = seq[-1]
                    if INVERSE_MAP.get(last) == gname:
                        continue
                    if last == 'H' and gname == 'H':
                        continue

                new_mat = normalize_to_su2(GATES[gname] @ mat)
                new_seq = seq + (gname,)

                # Skip near-duplicates
                is_dup = False
                for existing_seq, existing_mat in next_level.items():
                    if operator_norm_distance(new_mat, existing_mat) < 1e-10:
                        is_dup = True
                        break
                if not is_dup:
                    next_level[new_seq] = new_mat

        for seq, mat in next_level.items():
            approximations.append((mat, list(seq)))
        current_level = next_level

    print(f"  Total: {len(approximations)} sequences")
    return approximations


def find_basic_approximation(U, table):
    """Find the closest sequence in the lookup table to U."""
    best_d, best_m, best_s = float('inf'), np.eye(2, dtype=complex), []
    for mat, seq in table:
        d = operator_norm_distance(U, mat)
        if d < best_d:
            best_d, best_m, best_s = d, mat, seq
    return best_m, best_s, best_d


# ============================================================
# 4. GROUP COMMUTATOR DECOMPOSITION — Paper Section 4.1
# ============================================================

def gc_decompose(delta):
    """
    Balanced group commutator decomposition.
    Given Δ near identity, find V, W so Δ = VWV†W†
    with d(I,V), d(I,W) ≈ sqrt(d(I,Δ)/2).

    Steps:
      1. Extract rotation angle θ from Δ
      2. Solve Eq.(10) numerically for φ using brentq
      3. Build V₀ = Rot_x(φ), W₀ = Rot_y(φ)
      4. Find conjugation S via eigendecomposition
      5. Return Ṽ = SV₀S†, W̃ = SW₀S†
    """
    I = np.eye(2, dtype=complex)
    if operator_norm_distance(I, delta) < 1e-12:
        return I.copy(), I.copy()

    # Step 1: rotation angle of Δ
    cos_ht = np.clip(np.real(np.trace(delta)) / 2, -1, 1)
    theta = 2 * np.arccos(cos_ht)
    if theta < 1e-12:
        return I.copy(), I.copy()

    # Step 2: solve Eq.(10) for φ
    #   sin(θ/2) = 2 sin²(φ/2) sqrt(1 - sin⁴(φ/2))
    def comm_angle(phi):
        s = np.sin(phi / 2)
        val = 2 * s**2 * np.sqrt(max(0, 1 - s**4))
        return 2 * np.arcsin(min(val, 1.0))

    hi = 0.1
    while comm_angle(hi) < theta and hi < np.pi:
        hi *= 1.5
    hi = min(hi, np.pi - 1e-6)

    try:
        phi = brentq(lambda p: comm_angle(p) - theta, 1e-8, hi)
    except ValueError:
        return I.copy(), I.copy()

    # Step 3: canonical commutator
    V0 = rotation_about_axis([1, 0, 0], phi)
    W0 = rotation_about_axis([0, 1, 0], phi)
    comm = normalize_to_su2(V0 @ W0 @ V0.conj().T @ W0.conj().T)

    # Step 4: find S via eigendecomposition
    # Both delta and comm are rotations by θ about different axes.
    # delta = S · comm · S†, so S = P · Q† where
    # delta = P·D·P†, comm = Q·D·Q† (matched eigenvalues).
    evals_d, evecs_d = np.linalg.eig(delta)
    evals_c, evecs_c = np.linalg.eig(comm)

    idx_d = np.argsort(np.angle(evals_d))
    idx_c = np.argsort(np.angle(evals_c))
    P = evecs_d[:, idx_d]
    Q = evecs_c[:, idx_c]

    S = normalize_to_su2(P @ Q.conj().T)

    # Try swapped eigenvalue pairing too, pick better one
    Q2 = evecs_c[:, idx_c[::-1]]
    S2 = normalize_to_su2(P @ Q2.conj().T)

    r1 = normalize_to_su2(S @ comm @ S.conj().T)
    r2 = normalize_to_su2(S2 @ comm @ S2.conj().T)
    if operator_norm_distance(delta, r2) < operator_norm_distance(delta, r1):
        S = S2

    # Step 5: conjugated V, W
    V_tilde = normalize_to_su2(S @ V0 @ S.conj().T)
    W_tilde = normalize_to_su2(S @ W0 @ S.conj().T)
    return V_tilde, W_tilde


# ============================================================
# 5. THE SOLOVAY-KITAEV ALGORITHM — Paper Section 3
# ============================================================

def solovay_kitaev(U, n, table):
    """
    function Solovay-Kitaev(Gate U, depth n):
      if n == 0: Return Basic Approximation to U
      else:
        U_{n-1} = SK(U, n-1)
        V, W    = GC-Decompose(U · U_{n-1}†)
        V_{n-1} = SK(V, n-1)
        W_{n-1} = SK(W, n-1)
        Return V_{n-1} · W_{n-1} · V_{n-1}† · W_{n-1}† · U_{n-1}
    """
    if n == 0:
        mat, seq, _ = find_basic_approximation(U, table)
        return mat, seq

    U_prev, seq_prev = solovay_kitaev(U, n - 1, table)
    delta = normalize_to_su2(U @ U_prev.conj().T)
    V, W = gc_decompose(delta)

    V_prev, seq_V = solovay_kitaev(V, n - 1, table)
    W_prev, seq_W = solovay_kitaev(W, n - 1, table)

    U_n = normalize_to_su2(
        V_prev @ W_prev @ V_prev.conj().T @ W_prev.conj().T @ U_prev
    )

    seq_V_dag = [INVERSE_MAP[g] for g in reversed(seq_V)]
    seq_W_dag = [INVERSE_MAP[g] for g in reversed(seq_W)]
    full_seq = seq_V + seq_W + seq_V_dag + seq_W_dag + seq_prev

    return U_n, full_seq


# ============================================================
# 6. CIRCUIT SIMULATION + PLOTTING
# ============================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Build lookup table
    table = build_basic_approximations(max_length=12)

    # Define circuit: q|0⟩ ── H ── Rz(π/8) ── Measure
    Rz_pi8 = normalize_to_su2(rotation_about_axis([0, 0, 1], np.pi / 8))
    U_ideal = Rz_pi8 @ GATES['H']
    ket_0 = np.array([1, 0], dtype=complex)
    psi_ideal = U_ideal @ ket_0

    print(f"\nCircuit: q|0⟩ ── H ── Rz(π/8) ── Measure")
    print(f"Ideal P(|0⟩) = {abs(psi_ideal[0])**2:.6f}")
    print(f"Ideal P(|1⟩) = {abs(psi_ideal[1])**2:.6f}\n")

    # Compile at each depth
    max_depth = 3
    depths, errors, fidelities, lengths = [], [], [], []

    print(f"{'n':>3} | {'ε (distance)':>12} | {'Fidelity':>12} | "
          f"{'Gates':>6} | {'Time':>8}")
    print("-" * 55)

    for depth in range(max_depth + 1):
        t0 = time.time()
        Rz_compiled, gate_seq = solovay_kitaev(Rz_pi8, depth, table)
        dt = time.time() - t0

        U_compiled = Rz_compiled @ GATES['H']
        eps = operator_norm_distance(Rz_pi8, Rz_compiled)
        psi_compiled = U_compiled @ ket_0
        fidelity = abs(np.vdot(psi_ideal, psi_compiled)) ** 2

        print(f"{depth:>4} | {eps:>12.4e} | {fidelity:>12.8f} | "
              f"{len(gate_seq):>6} | {dt:>7.3f}s")

        depths.append(depth)
        errors.append(eps)
        fidelities.append(fidelity)
        lengths.append(len(gate_seq))

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(depths, errors, 'o-', color='#534AB7', linewidth=2.5,
             markersize=8, markerfacecolor='#534AB7')
    ax1.set_xlabel('Recursion depth n', fontsize=13)
    ax1.set_ylabel('ε = ‖U_target − U_compiled‖', fontsize=13)
    ax1.set_title('Operator Norm Distance vs Depth', fontsize=14)
    ax1.set_xticks(depths)
    ax1.grid(True, alpha=0.3)

    ax2.plot(depths, [f * 100 for f in fidelities], 'o-', color='#0F6E56',
             linewidth=2.5, markersize=8, markerfacecolor='#0F6E56')
    ax2.set_xlabel('Recursion depth n', fontsize=13)
    ax2.set_ylabel('Fidelity (%)', fontsize=13)
    ax2.set_title('State Fidelity vs Depth', fontsize=14)
    ax2.set_xticks(depths)
    ax2.set_ylim(97, 100.1)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('sk_distance_fidelity.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to sk_distance_fidelity.png")