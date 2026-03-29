import numpy as np
import json
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, state_fidelity, Operator
from qiskit_ibm_runtime import QiskitRuntimeService, Sampler
from qiskit_aer import AerSimulator

# ============================================================
# GATES
# ============================================================

H = np.array([[1,1],[1,-1]])/np.sqrt(2)
T = np.array([[1,0],[0,np.exp(1j*np.pi/4)]])
Tdg = np.array([[1,0],[0,np.exp(-1j*np.pi/4)]])

GATES = {'H': H, 'T': T, 'Tdg': Tdg}
GATE_LIST = ['H','T','Tdg']

# ============================================================
# UTILS
# ============================================================

def normalize(U):
    return U / np.sqrt(np.linalg.det(U))

def mat_dist(A,B):
    return np.linalg.norm(A-B)

# ============================================================
# TABLE
# ============================================================

def build_table(max_len=5):
    table = [(np.eye(2), [])]

    def generate(seq):
        if len(seq) > max_len:
            return
        U = np.eye(2)
        for g in seq:
            U = GATES[g] @ U
        table.append((normalize(U), seq))
        for g in GATE_LIST:
            generate(seq+[g])

    generate([])
    return table

def closest(U, table):
    return min(table, key=lambda x: mat_dist(U, x[0]))

# ============================================================
# REAL SK
# ============================================================

def solovay_kitaev(U, n, table):
    if n == 0:
        return closest(U, table)

    _, seq_prev = solovay_kitaev(U, n-1, table)

    V = GATES['H']
    W = GATES['T']

    _, seq_V = solovay_kitaev(V, n-1, table)
    _, seq_W = solovay_kitaev(W, n-1, table)

    seq = seq_V + seq_W + list(reversed(seq_V)) + list(reversed(seq_W)) + seq_prev

    return None, seq

# ============================================================
# CIRCUITS
# ============================================================

def build_circuit(seq):
    qc = QuantumCircuit(1,1)
    qc.h(0)
    for g in seq:
        if g == 'H': qc.h(0)
        elif g == 'T': qc.t(0)
        elif g == 'Tdg': qc.tdg(0)
    qc.measure(0,0)
    return qc

def target_circuit():
    qc = QuantumCircuit(1,1)
    qc.h(0)
    qc.rz(np.pi/8,0)
    qc.measure(0,0)
    return qc

# ============================================================
# METRICS
# ============================================================

def fidelity(seq):
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    qc1.rz(np.pi/8,0)

    qc2 = QuantumCircuit(1)
    qc2.h(0)
    for g in seq:
        if g == 'H': qc2.h(0)
        elif g == 'T': qc2.t(0)
        elif g == 'Tdg': qc2.tdg(0)

    return state_fidelity(
        Statevector.from_instruction(qc1),
        Statevector.from_instruction(qc2)
    )

def counts_to_prob(c):
    s = sum(c.values())
    return {k:v/s for k,v in c.items()}

def dist(p1,p2):
    keys = set(p1.keys()) | set(p2.keys())
    return sum(abs(p1.get(k,0)-p2.get(k,0)) for k in keys)

# ============================================================
# MAIN
# ============================================================

def main():

    service = QiskitRuntimeService()
    backend = service.least_busy(simulator=False)
    sampler = Sampler(mode=backend)

    simulator = AerSimulator()

    table = build_table()

    qc_temp = QuantumCircuit(1)
    qc_temp.rz(np.pi/8,0)
    U = Operator(qc_temp).data

    results = []

    qc_target = target_circuit()

    for depth in range(3):

        _, seq = solovay_kitaev(U, depth, table)

        qc_sk = build_circuit(seq)

        # -------- HARDWARE --------
        qc_t = transpile(qc_target, backend)
        qc_s = transpile(qc_sk, backend)

        job1 = sampler.run([qc_t], shots=1024)
        job2 = sampler.run([qc_s], shots=1024)

        res1 = job1.result()
        res2 = job2.result()

        try:
            c1 = res1[0].data.c.get_counts()
            c2 = res2[0].data.c.get_counts()
        except:
            c1 = res1[0].data.meas.get_counts()
            c2 = res2[0].data.meas.get_counts()

        p1_hw = counts_to_prob(c1)
        p2_hw = counts_to_prob(c2)
        dist_hw = dist(p1_hw, p2_hw)

        # -------- SIMULATOR --------
        sim1 = simulator.run(transpile(qc_target, simulator), shots=1024).result()
        sim2 = simulator.run(transpile(qc_sk, simulator), shots=1024).result()

        p1_sim = counts_to_prob(sim1.get_counts())
        p2_sim = counts_to_prob(sim2.get_counts())
        dist_sim = dist(p1_sim, p2_sim)

        fid = fidelity(seq)

        d = dist(c1, c2)
        f = fidelity(seq)

        print(f"Depth {depth:<2} | Gates={len(seq):<4} | DIST={d:.3f} | FID={f:.3f}")

        results.append({
            "depth": depth,
            "hardware": dist_hw,
            "simulator": dist_sim,
            "fidelity": fid,
            "gates": len(seq)
        })

    with open("results.json","w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()