"""nitrogen_projection.py K [million samples] - projection of an all-electron ECG state of the nitrogen atom (4S)
onto every determinant (5 alpha, 2 beta electrons) of the cc-pVDZ orbital space, by Monte Carlo integration.

Input (data/):   nitrogen_K<K>_basis.txt, nitrogen_YHY_operator.txt, nitrogen_coefficients.json
Output (data/):  nitrogen_projection_K<K>.npz, read by nitrogen_ranking.py

The state is Psi = sum_k c_k X phi_k / sqrt(S_kk) with
  phi_k = det[r_i r_j r_l] exp(-r' A_k r),   A_k = L_k L_k',   (i, j, l) selected by the ZIndex of the function,
  X     = the spin projector of the basis (Y'Y, 5,040 signed permutations of the seven electrons),
  S_kk  = <phi_k| X |phi_k>.
All 5,040 permutations are summed for every sample. The amplitudes are absolute: <Psi|Psi> = 1.

The samples come from a mixture of two densities: the Gaussians of the state, broadened and symmetrized over all
permutations, and independent electrons with exponents that span those of the orbital products. Three stages use the
estimate of the previous stage as control variate, which leaves the result unbiased. The statistical noise is then
reduced with the exact symmetry of the state: odd parity, L = 0, S = 3/2.

Checks printed: the normalization of the coefficients, <S^2> = 3.75 before the symmetry is imposed, an integral with
a known value, and the norm and the energy of the projection.

The default (8 million samples in the last stage) takes about 20 minutes per state on a laptop GPU with 8 GB. A GPU
is strongly recommended. The random numbers have fixed seeds; another device or library version draws other samples,
and its results agree within the Monte Carlo error.
"""
import itertools
import json
import sys
import time

import numpy as np
import torch
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import cistring, spin_op

K = int(sys.argv[1])
NSAMP = int(float(sys.argv[2])*1e6) if len(sys.argv) > 2 else 8_000_000
NA, NB = 5, 2                                   # alpha and beta electrons
NBLOCK, BATCH = 20, 400                         # independent blocks of samples, samples per batch
TAUS, WTS = (1.6,), (1.,)                       # broadening of the Gaussians of the state, and its weights
FRAC_ORB = .35                                  # fraction of samples from the independent-electron density ...
EXP_ORB = [.12, .3, .8, 2.5, 10., 60., 400.]    # ... its exponents
WT_ORB = [.12, .24, .24, .12, .12, .10, .06]    # ... and their weights
dev, F = "cuda" if torch.cuda.is_available() else "cpu", torch.float32


def T(a, d=F):
    return torch.as_tensor(np.asarray(a), device=dev, dtype=d)


def sgn(s):
    return (-1)**sum(a > b for a, b in itertools.combinations(s, 2))


# ---------------------------------------------------------------- the ECG state
rows = np.loadtxt(f"data/nitrogen_K{K}_basis.txt")
zindex, vechL = rows[:, 1].astype(int), rows[:, 2:]
co = json.load(open("data/nitrogen_coefficients.json"))[f"K{K}"]
op = np.loadtxt("data/nitrogen_YHY_operator.txt")
X, PERM = op[:, 0], op[:, 1:8].astype(int)-1
xd = {tuple(p): v for p, v in zip(PERM, X)}
ident = tuple(range(7))
kappa = sum(v*xd[tuple(int(i) for i in np.argsort(p))] for p, v in xd.items())/xd[ident]     # X^2 = kappa X


def swap0(i):
    return tuple(i if j == 0 else 0 if j == i else j for j in range(7))


A0 = [i for i in range(7) if i == 0 or xd[swap0(i)] == -xd[ident]]      # electrons antisymmetric with the first: alpha
B0 = [i for i in range(7) if i not in A0]
assert len(A0) == NA

# prefactor triples selected by ZIndex: all triples of the seven electrons, ordered by their largest index
BFPI = np.array(sorted(itertools.combinations(range(7), 3), key=lambda t: (t[2], t[0], t[1])))
z3 = BFPI[zindex-1]
A = []
for v in vechL:                                 # vechL: lower triangle, column by column
    L = np.zeros((7, 7))
    it = iter(v)
    for i in range(7):
        for j in range(i, 7):
            L[j, i] = next(it)
    A.append(L@L.T)
A = np.stack(A)


def overlaps():
    """S_kl = <phi_k| X |phi_l> in closed form"""
    S = np.zeros((K, K))
    for p, x in zip(PERM, X):
        q = np.argsort(p)
        Ap = A[:, q][:, :, q]                                  # (P phi_l)(r) = phi_l(r_p): its matrix and its triple
        M = A[:, None]+Ap[None]
        iM = np.linalg.inv(M)
        sub = iM[np.arange(K)[:, None, None, None], np.arange(K)[None, :, None, None],
                 z3[:, None, :, None], p[z3][None, :, None, :]]/2
        S += x*6*np.linalg.det(sub)*np.pi**10.5/np.linalg.det(M)**1.5
    return S


c, Skk = np.array(co["c"]), np.array(co["S_diag"])
S_ = overlaps()
norm = c@(S_/np.sqrt(np.outer(Skk, Skk)))@c
print(f"K = {K}, E = {co['E']:.9f} Ha; alpha electrons {[i+1 for i in A0]}, beta {[i+1 for i in B0]}")
print(f"coefficients: c'Sc = {norm:.10f}, largest relative deviation of S_kk {np.abs(np.diag(S_)/Skk-1).max():.1e}")
assert abs(norm-1) < 1e-7
ct = c/np.sqrt(Skk)

# ---------------------------------------------------------------- the orbital space and its exact ground state
mol = gto.M(atom="N 0 0 0", basis="cc-pVDZ", spin=3, verbose=0, symmetry="SO3")     # SO3: axis-aligned p and d orbitals
mo = np.array(scf.ROHF(mol).run(conv_tol=1e-12).mo_coeff)
norb = mo.shape[1]
h1, eri = mo.T@scf.hf.get_hcore(mol)@mo, ao2mo.kernel(mol, mo)
eF, ci = fci.direct_spin1.FCI(mol).kernel(h1, eri, norb, (NA, NB))
ci = np.asarray(ci)


def occ(n):
    return np.array([[b for b in range(norb) if s >> b & 1] for s in cistring.make_strings(range(norb), n)])


oa, ob = occ(NA), occ(NB)
q0 = np.array([[.31, .47, .73]])
allowed = np.ones(ci.shape, bool)               # 4S is odd: every reflection changes the sign of the state
for m in ((-1, 1, 1), (1, -1, 1), (1, 1, -1)):
    par = np.sign((mol.eval_gto("GTOval", q0*np.array(m))@mo)[0]*(mol.eval_gto("GTOval", q0)@mo)[0])
    allowed &= np.outer(par[oa].prod(1), par[ob].prod(1)) == -1
print(f"E_FCI {eF:.8f} Ha; symmetry-allowed determinants {allowed.sum()} of {ci.size}; "
      f"FCI weight on them {np.sum(ci[allowed]**2):.12f}")


def aos(r):
    """atomic orbitals at r (n, 7, 3) -> (n, 7, nao)"""
    r2 = (r**2).sum(-1)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    o = []
    for b in range(mol.nbas):
        R = torch.exp(-r2[..., None]*T(mol.bas_exp(b)))@T(mol._libcint_ctr_coeff(b))
        ang = {0: lambda: [torch.full_like(x, 0.28209479177387814)],
               1: lambda: [0.4886025119029199*q for q in (x, y, z)],
               2: lambda: [1.0925484305920792*x*y, 1.0925484305920792*y*z, 0.31539156525252005*(2*z*z-x*x-y*y),
                           1.0925484305920792*x*z, 0.5462742152960396*(x*x-y*y)]}[mol.bas_angular(b)]()
        for ic in range(R.shape[-1]):
            o += [R[..., ic]*a for a in ang]
    return torch.stack(o, -1)


t = np.random.default_rng(1).normal(size=(50, 7, 3))
err = np.abs(aos(T(t)).cpu().numpy().reshape(350, -1)-mol.eval_gto("GTOval", t.reshape(-1, 3))).max()
print(f"orbital values, largest deviation from pyscf {err:.1e}")
assert err < 1e-5

tabs = {}                                       # Laplace expansion of the orbital determinants
for m in range(2, 6):
    strings = [tuple(s) for s in occ(m)]
    idx = {tuple(s): i for i, s in enumerate(occ(m-1).tolist())} if m > 2 else {(i,): i for i in range(norb)}
    tabs[m] = [(torch.tensor([s[j] for s in strings], device=dev),
                torch.tensor([idx[s[:j]+s[j+1:]] for s in strings], device=dev), (-1)**(m-1-j)) for j in range(m)]


def minors(M):
    """orbital values M (n, m, norb) -> the m x m determinants of all orbital strings"""
    D = M[:, 0]
    for m in range(2, M.shape[1]+1):
        N = 0
        for col, sub, s in tabs[m]:
            N = N+s*M[:, m-1][:, col]*D[:, sub]
        D = N
    return D


# ---------------------------------------------------------------- the sampling density
# weight of each Gaussian: |coefficient| times the norm of phi_k without the projector
nrm = np.array([6*np.linalg.det(np.linalg.inv(2*A[k])[np.ix_(z3[k], z3[k])]/2)*np.pi**10.5/np.linalg.det(2*A[k])**1.5
                for k in range(K)])
w = np.abs(ct)*np.sqrt(nrm)
w /= w.sum()
TAU = TAUS[0]
lgt = T(np.log(w)+1.5*(np.linalg.slogdet(A)[1]-7*np.log(TAU*np.pi)))    # log density of N(0, A^-1 TAU/2)
Ch = T(np.stack([np.linalg.cholesky(np.linalg.inv(a)/2) for a in A]))
wt, taut, wtt, bo_, vo_ = T(w), T(TAUS), T(WTS), T(EXP_ORB), T(WT_ORB)

# r'A_k r for every permutation, from the Gram matrix G of the seven positions: sum_ij A_k[ij] G[p_i, p_j]
iu = np.triu_indices(7)
gi = torch.as_tensor(PERM[:, iu[0]]*7+PERM[:, iu[1]], device=dev)
Aq = T(np.stack([(a*(2-np.eye(7)))[iu] for a in A])).T
# prefactor det[r_i r_j r_l] for every permutation: index and sign of the ordered triple
tri = np.array(list(itertools.combinations(range(7), 3)))
lk, ls = np.zeros((7, 7, 7), int), np.zeros((7, 7, 7))
for m, tr in enumerate(map(tuple, tri)):
    for o in itertools.permutations(range(3)):
        u = tuple(tr[i] for i in o)
        lk[u], ls[u] = m, sgn(o)
pz = PERM[:, z3]
pidx = torch.as_tensor(lk[pz[..., 0], pz[..., 1], pz[..., 2]], device=dev)
xv = T(X/np.sqrt(120*2*kappa))
psg = T(ls[pz[..., 0], pz[..., 1], pz[..., 2]])*T(ct)*xv[:, None]
trit, perm = torch.as_tensor(tri, device=dev), torch.as_tensor(PERM, device=dev)
a0, b0, mot = torch.tensor(A0, device=dev), torch.tensor(B0, device=dev), T(mo)


def run(nsamp, ref, seed):
    """block estimates of the amplitudes; ref: control variate (the estimate stays unbiased for any ref)"""
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    nbat = max(1, nsamp//(NBLOCK*BATCH))
    R = None if ref is None else T(ref)
    acc = torch.zeros((NBLOCK, len(oa), len(ob)), device=dev, dtype=torch.float64)
    t0, c1, c2 = time.time(), 0., 0.
    for B in range(NBLOCK):
        for _ in range(nbat):
            # samples: a Gaussian of the state with permuted electrons, or independent electrons
            k = torch.multinomial(wt, BATCH, replacement=True, generator=gen)
            x = torch.einsum("nij,njx->nix", Ch[k], torch.randn((BATCH, 7, 3), device=dev, dtype=F, generator=gen))
            x = x*taut[torch.multinomial(wtt, BATCH, replacement=True, generator=gen)][:, None, None]**.5
            pr = perm[torch.randint(5040, (BATCH,), device=dev, generator=gen)]
            x = torch.gather(x, 1, pr[..., None].expand(-1, -1, 3))
            orb = torch.rand(BATCH, device=dev, generator=gen) < FRAC_ORB
            be = bo_[torch.multinomial(vo_, 7*BATCH, replacement=True, generator=gen)].reshape(BATCH, 7, 1)
            y = torch.randn((BATCH, 7, 3), device=dev, dtype=F, generator=gen)/(2*be)**.5
            x = torch.where(orb[:, None, None], y, x)
            # log of the sampling density
            q = (x@x.transpose(1, 2)).reshape(BATCH, 49)[:, gi]@Aq                  # (n, 5040, K)
            g = torch.logsumexp(torch.stack([torch.logsumexp((lgt-q/t).reshape(BATCH, -1), 1)+np.log(v)
                                             + 10.5*np.log(TAU/t) for t, v in zip(TAUS, WTS)]), 0)-np.log(5040.)
            lo = (((x**2).sum(-1)[..., None]*-bo_).exp()*vo_*(bo_/np.pi)**1.5).sum(-1).clamp_min(1e-37).log().sum(1)
            g = torch.logaddexp(g+np.log(1-FRAC_ORB), lo+np.log(FRAC_ORB))
            # Psi / density, with all 5,040 permutations
            r3 = x[:, trit]
            dt = (r3[:, :, 0]*torch.cross(r3[:, :, 1], r3[:, :, 2], dim=-1)).sum(-1)
            f = (torch.exp(-q-g[:, None, None])*dt[:, pidx]*psg).sum((1, 2))
            mv = aos(x)@mot
            ma, mb = minors(mv[:, a0]), minors(mv[:, b0])
            if R is not None:
                u = ((ma@R)*mb).sum(1)
                f = f-u*torch.exp(-g)/240
                v = u.double()**2*torch.exp(-g.double())/240
                c1 += v.sum().item()
                c2 += (v**2).sum().item()
            acc[B] += ((ma*f[:, None]).T@mb).double()
    b, n = acc.cpu().numpy()/(nbat*BATCH), NBLOCK*nbat*BATCH
    if R is not None:
        b, r2 = b+ref, np.sum(ref**2)
        print(f"  integral with a known value, sampled/exact = {c1/n/r2:.5f} +- {((c2/n-(c1/n)**2)/n)**.5/r2:.5f}")
    print(f"{n:,} samples, {time.time()-t0:.0f} s", flush=True)
    return b


# ---------------------------------------------------------------- exact symmetry of the state
Mx = np.einsum("pi,xpq,qj->xij", mo, mol.intor("int1e_cg_irxp"), mo)
c1e = fci.direct_nosym.contract_1e


def L2(a):
    return -sum(c1e(m, c1e(m, a, norb, (NA, NB)), norb, (NA, NB)) for m in Mx)


def S2(a):
    return spin_op.contract_ss(a, norb, (NA, NB))


def clean(a):
    """projection onto odd parity, L = 0, S = 3/2"""
    a = np.where(allowed, a, 0)
    for l in range(8, 0, -1):                   # L = 8 is the largest value in this space
        a = a-L2(a)/(l*(l+1))
    for S in (3.5, 2.5):
        a = a-(S2(a)-3.75*a)/(S*(S+1)-3.75)
    return a


def stage(n, ref, seed):
    raw = run(n, ref, seed)
    tot = raw.sum(0)
    s2 = sum(np.sum(S2(b)*(tot-b)) for b in raw)/sum(np.sum(b*(tot-b)) for b in raw)
    b = np.array([clean(x) for x in raw])
    print(f"  <S^2> before the symmetry is imposed {s2:.4f}; squared norm {np.sum(b.mean(0)**2):.5f}, "
          f"of which noise {np.sum(b.var(0, ddof=1))/NBLOCK:.1e}", flush=True)
    return b, s2


b, _ = stage(max(NSAMP//8, 160000), None, 1)
b, _ = stage(max(NSAMP//4, 160000), b.mean(0), 2)
b, s2 = stage(NSAMP, b.mean(0), 3)

# ---------------------------------------------------------------- norm and energy: products of different blocks only
g2 = fci.direct_spin1.absorb_h1e(h1, eri, norb, (NA, NB), .5)
tot = b.sum(0)
wd = [np.sum(x*(tot-x))/(NBLOCK-1) for x in b]
ed = [np.sum(fci.direct_spin1.contract_2e(g2, x, norb, (NA, NB))*(tot-x))/(NBLOCK-1) for x in b]
od = np.array([np.sum(x*ci) for x in b])
W, E = np.mean(wd), np.mean(ed)/np.mean(wd)+mol.energy_nuc()
je = [(sum(ed)-e)/(sum(wd)-v) for e, v in zip(ed, wd)]
print(f"squared norm of the projection {W:.5f} +- {np.std(wd)/NBLOCK**.5:.5f}; its energy {E:.5f} +- "
      f"{np.std(je)*(NBLOCK-1)**.5:.5f} Ha; squared overlap with FCI, normalized {od.mean()**2/W:.5f}")
s = np.sign(od.mean())
np.savez_compressed(f"data/nitrogen_projection_K{K}.npz", amp=s*b.mean(0), amp_a=s*b[::2].mean(0),
                    amp_b=s*b[1::2].mean(0), err=b.std(0)/NBLOCK**.5, mo=mo, ci=ci, allowed=allowed, K=K,
                    E_ecg=co["E"], norm2=W, E_proj=E, E_fci=eF, S2=s2, samples=NSAMP)
