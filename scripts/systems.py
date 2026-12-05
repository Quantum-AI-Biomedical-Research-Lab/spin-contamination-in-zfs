"""Shared setup of the 12-qubit systems (CH2, NH, NH_stretch, O2) and TMM: ROHF, CAS active space with the fixed
orbital gauge, CASCI ground state of the target spin, spin-spin MO integrals and active-space Hamiltonian."""
import warnings
warnings.filterwarnings('ignore')
from pyscf import gto, scf, mcscf, ao2mo
from zfs import ss_mo_ints
from run import SYSTEMS, select_pi_orbitals, axis_gauge


def setup(name):
    atom, ncas, nelecas, _ = SYSTEMS[name]
    mol = gto.M(atom=atom, basis='cc-pvdz', spin=nelecas[0] - nelecas[1], verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    S = 0.5 * (nelecas[0] - nelecas[1])
    mc = mcscf.CASCI(mf, ncas, nelecas)
    if name == 'TMM':
        mc.mo_coeff = mc.sort_mo([i + 1 for i in select_pi_orbitals(mol, mf, ncas, nelecas)])
    else:
        mc.mo_coeff = axis_gauge(mol, mf, mc.ncore, ncas)
    mc.fcisolver.conv_tol = 1e-12
    mc.fix_spin_(ss=S * (S + 1)); mc.kernel()
    F = ss_mo_ints(mol, mc.mo_coeff[:, mc.ncore:mc.ncore + ncas])
    h1, ecore = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
    return mol, mc, F, S, ncas, nelecas, h1, ecore, eri

