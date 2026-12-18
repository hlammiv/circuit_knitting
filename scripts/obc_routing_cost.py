"""CNOTs per first-order Trotter step after routing on a line (opt level 3), OBC vs PBC.
Same gate decomposition as functions.ipynb (fermion_hopping = U_fh,2)."""
import sys, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
def hop(eps):
    c=QuantumCircuit(3); c.sxdg(1); c.s(1); c.cx(0,1); c.sx(0); c.cx(0,2)
    c.rx(-eps/4,0); c.ry(-eps/4,2); c.cx(0,2); c.sxdg(0); c.cx(0,1); c.sdg(1); c.sx(1); return c
def step(N, pbc, eps=0.2, m=0.1):
    nq=2*N if pbc else 2*N-1; c=QuantumCircuit(nq)
    for n in range(0,2*N,2): c.rz(m*eps*(-1)**(n//2+1),n)
    for l in range(1,nq,2): c.rx(eps,l)
    for start in (0,2):
        for n in range(start,2*N,4):
            if not pbc and n==2*N-2: continue
            c.compose(hop(eps),[n,n+1,(n+2)%(2*N)],inplace=True)
    return c
N=int(sys.argv[1]); pbc=sys.argv[2]=="pbc"; seeds=int(sys.argv[3])
c=step(N,pbc); raw=c.count_ops().get('cx',0)
cm=CouplingMap.from_line(c.num_qubits)
counts=[transpile(c,coupling_map=cm,basis_gates=['cx','rz','sx','x'],optimization_level=3,
        initial_layout=list(range(c.num_qubits)),seed_transpiler=s).count_ops().get('cx',0) for s in range(seeds)]
print(f"{'PBC' if pbc else 'OBC'} N_s={N}: raw {raw} CNOTs, routed min {min(counts)} max {max(counts)} (seeds={seeds})")
