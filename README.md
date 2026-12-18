# vertex_algebras

Vertex algebras and vertex superalgebras for [SageMath](https://www.sagemath.org).

**Status:** preview release (version 0.1.0a6). The interface may still
change.

What's new in each version: [`CHANGELOG.md`](https://github.com/sage-vertex-algebras/vertexalgebras/blob/main/CHANGELOG.md).

## What it does

- **Universal vertex algebras** from strong generators and their OPEs
  (`UniversalVertexAlgebra`), with coefficients written as normally
  ordered expressions (`NormallyOrderedExpressions`); Jacobi identity
  checks; conformal vectors, conformal weights and gradings.
- **A catalog** with the names of Sage's Lie conformal algebras:
  `vertex_algebras.Virasoro(R, c)`, `NeveuSchwarz`, `N2`, `Affine`,
  `BosonicGhosts`, `FermionicGhosts`, `FreeBosons`, `FreeFermions`, `Weyl`,
  `Abelian`, and `Lattice`, `W3`, `W`; both directions to Sage's Lie
  conformal algebras (`V.lie_conformal_algebra()`,
  `universal_enveloping_vertex_algebra`).
- **Basic classical Lie superalgebras** from a Cartan matrix with odd simple
  roots or by name (sl(m|n), psl(m|m), osp(m|n), D(2,1;a), F(4), G(3)), with
  the invariant form normalised as in Kac–Wakimoto (`LieSuperalgebra`).
- **Universal affine vertex (super)algebras** of a Cartan type, a Lie
  superalgebra, a Sage Lie algebra or structure constants, with the
  Sugawara vector on request (`UniversalAffineVertexAlgebra`).
- **Ghost systems and free fields:** βγ and bc systems of any rank and free
  superfermions of a Gram matrix, with their usual conformal vectors
  (`BosonicGhosts`, `FermionicGhosts`, `FreeSuperFermions`).
- **Lattice vertex algebras** of integral, possibly indefinite, forms
  (`LatticeVertexAlgebra`), and **tensor products** of any of these
  (`V.tensor(W)`).
- **Constructions:** subalgebras with their strong generators
  (`V.subalgebra`), ideals and quotients (`V.ideal`, `V.quotient`, `V / I`),
  presentations by generators and relations (`S.presentation()`),
  commutants and cosets (`V.commutant`); weight spaces, characters
  (`V.character`) and singular vectors.
- **Morphisms** given by images of generators (`V.hom(images, W)`), with
  composition, kernels and images.
- **W-algebras** by quantum Hamiltonian reduction (Kac–Roan–Wakimoto):
  `WAlgebra(R, g, f, k)` for a Lie superalgebra, a nilpotent (`'minimal'`,
  `'principal'`, a Jordan type for the classical types, e.g. `[3, 1]` for
  `sl_4` or `([2, 1], [1])` for `sl(3|1)`, roots or an element) and a
  level, as a universal vertex algebra (its conformal vector with
  `conformal_vector='reduction'`); the reduction of highest weight
  modules (`M.quantum_hamiltonian_reduction(f)`: Verma modules and their
  simple quotients, by the theorems of Kac–Wakimoto and Arakawa).
- **Zhu algebras** of universal vertex algebras and of their quotients
  (`V.zhu_algebra()`, `Q.zhu_algebra_up_to(W)`), also H-twisted (Ramond
  sectors: `V.zhu_algebra(twist='ramond')`), and the **higher Zhu
  algebras** of Dong–Li–Mason (`V.zhu_algebra(level=n)`); modules over
  them (`A.module(...)`, `A.verma_module(λ)`).
- **Zhu's C_2 algebra** R_V = V/C_2(V) with its Poisson bracket
  (`V.c2_algebra()`): characters, presentations and C_2-cofiniteness up
  to a weight, the associated variety, and the arc algebra with a test of
  classical freeness up to a weight.
- **Modules:** the adjoint module, the simple modules of lattice vertex
  algebras (`V.simple_module(λ)`, `V.simple_modules()`), modules induced
  from modules over the Zhu algebra (`V.induced_module(U)`,
  `Q.induced_module_up_to(U, ...)` for quotients); submodules, the
  maximal submodule, quotients and simple quotients
  (`M.simple_quotient()`), direct sums, singular vectors
  (`M.find_singular`); twists, pullbacks and spectral flow; module
  morphisms (`M.hom(images, N)`, `Hom(M, N).basis()`).
- **Fusion products** by the Nahm–Gaberdiel–Kausch algorithm
  (`M.fusion_product(N)`), as quotients up to a depth; for lattice vertex
  algebras the known product `V_{λ+L} ⊠ V_{μ+L} = V_{λ+μ+L}`.
- **Extensions:** projective covers, radical and socle series (Loewy
  layers) and Ext^1 up to a depth (`L.projective_cover`,
  `M.radical_series_up_to`, `M.ext1_up_to(N, ...)`).
- **OPE bootstrap:** OPE ansätze with unknown coefficients, solved through
  the Jacobi identities (`OPEBootstrap`).

Products are computed by C++ engines with [FLINT](https://flintlib.org)
coefficients over the rationals, finite fields, number fields, polynomial
rings and their fraction fields, optionally in several threads; other
coefficient rings use pure Python. Every algebra is a Sage parent
in a category of vertex algebras, and `TestSuite` checks the vertex algebra
axioms.

## Requirements

- SageMath 10.10 or later (Python 3.12 to 3.14).
- To build: a C++17 compiler, pkg-config, and the FLINT (3.0 or later) and
  GMP headers. A conda environment with Sage and `cxx-compiler` has all
  of them (see below); pip fetches the other build tools (Cython, meson,
  meson-python, ninja) itself.

Linux and macOS are supported. On Windows, use Sage in the Windows
Subsystem for Linux (WSL), as Sage itself recommends.

## Installation

There are three ways to install the package:

- **Quick install**: a script installs Sage and the package, asking
  before each step. For anyone new to conda and pip.
- **With conda and pip**: the same steps by hand, for those who already
  use conda or have Sage installed.
- **From the repository**: for development.

The sections after them apply whichever way you installed: using the
notebooks, testing the installation, upgrading, uninstalling, and
troubleshooting (what to do if you get stuck).

### Quick install

The script `install.sh` works on Linux, on macOS and on Windows (in the
Windows Subsystem for Linux). Asking before each one, it installs:

1. on macOS, Apple's Command Line Tools, which the compiler of step 4
   needs;
2. [Miniforge](https://github.com/conda-forge/miniforge), a minimal
   conda, in `~/miniforge3` (unless conda is installed already);
3. a conda environment `sage` with Sage, Python and Jupyter, from
   conda-forge (unless one with Sage 10.10 or later exists): about 2 GB
   to download, 5–15 minutes;
4. the package, from PyPI (pip compiles its C++ part, about a minute);
5. a copy of the example notebooks, in the folder
   `~/vertex-algebra-notebooks`.

It needs no administrator rights and does not change your shell settings.
What you decline is not installed, and what is there already is used, not
changed.

**Step 1: open a terminal.** On **Linux**, open a terminal (on Ubuntu:
Ctrl+Alt+T); on **macOS**, open the Terminal app (in Applications →
Utilities).

On **Windows**, first install the Windows Subsystem for Linux (WSL), a
Linux system inside Windows 10 (version 2004 or later) or Windows 11: Sage
does not run on Windows itself, and Sage recommends WSL. Open PowerShell
as administrator (right-click the Start button → "Terminal (Admin)" or
"Windows PowerShell (Admin)") and run

```powershell
wsl --install
```

Restart the computer when asked. Then open **Ubuntu** from the Start menu;
the first time, it asks you to choose a Linux user name and password. All
the following commands are typed in this Ubuntu window, not in
PowerShell. Microsoft's guide
[Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install) has
more details.

**Step 2: download the script and run it**, on any of the systems above:

```bash
curl -fsSLO https://raw.githubusercontent.com/sage-vertex-algebras/vertexalgebras/main/install.sh
bash install.sh
```

**Step 3: answer its questions** with `y` (yes) or `n` (no) and Enter.
On macOS without the Command Line Tools, the script opens Apple's
installer for them and stops: when that has finished, run
`bash install.sh` again.

**Step 4: start the notebooks.** At the end, the script shows the
commands for this. With the defaults they are:

```bash
source ~/miniforge3/bin/activate sage
cd ~/vertex-algebra-notebooks
sage -n jupyter
```

Jupyter opens in your web browser; "Using the notebooks" below continues
from there.

### With conda and pip

Sage 10.10 or later from conda-forge, the C++ compiler and pkg-config in
one environment, then the package and a copy of the example notebooks:

```bash
conda create -n sage -c conda-forge --override-channels "sage>=10.10" cxx-compiler pkg-config
conda activate sage
pip install --no-cache-dir sage-vertex-algebras
python -m vertex_algebras.examples ~/vertex-algebra-notebooks
cd ~/vertex-algebra-notebooks
sage -n jupyter
```

- In an existing environment with Sage 10.10 or later, add the compiler
  with `conda install -c conda-forge --override-channels cxx-compiler
  pkg-config`, then continue from `pip install`.
- On macOS, the compiler needs Apple's Command Line Tools
  (`xcode-select --install`).
- `--no-cache-dir` makes pip compile the package for this environment:
  otherwise pip may reuse a build from its cache, compiled against the
  FLINT of another environment.
- `python -m vertex_algebras.examples FOLDER` copies the example
  notebooks and the test suite to `FOLDER`, any path that does not exist
  yet.

**Other Sage installations.** The package is installed with pip into the
Python of an existing Sage installation. Sage is not a declared
dependency, because no single pip package name covers all the ways Sage
is installed; importing `vertex_algebras` checks the Sage version. These
routes have not been tested yet.

- **Sage built from source** has the build tools, FLINT and GMP:
  `sage -pip install sage-vertex-algebras`.
- **Sage from a Linux distribution** additionally needs the FLINT and GMP
  development headers (e.g. `flint-devel`) and a C++17 compiler from the
  distribution.

### From the repository (for development)

```
git clone https://github.com/sage-vertex-algebras/vertexalgebras.git
cd vertexalgebras
conda activate sage
conda install --freeze-installed meson meson-python ninja pkg-config   # once per environment
pip install --no-build-isolation -e .
```

`-e` makes an editable install: after a `git pull`, changed Python files
take effect at once, and changed C++ or Cython files are recompiled at the
next import. `--no-build-isolation` builds with the environment's own
tools and libraries. The notebooks are in the folder `examples` of the
clone.

### Using the notebooks

In every new terminal, first switch on the Sage environment:

```bash
source ~/miniforge3/bin/activate sage
```

(or `conda activate sage`, if conda is set up in your shell). The prompt
then begins with `(sage)`; `conda deactivate` switches the environment
off again. If the quick install used a conda that was installed already,
the command at the end of the script names its folder instead of
`~/miniforge3`.

Then go to the notebook folder and start Jupyter:

```bash
cd ~/vertex-algebra-notebooks
sage -n jupyter
```

Jupyter opens in your web browser with the list of notebooks (if it does
not, see "Troubleshooting"). Click the first notebook,
`01_getting_started.ipynb`. The kernel in the top right corner should
read "SageMath 10.x" (if Jupyter asks, choose SageMath). Run the cells
one after another with Shift+Enter. The terminal must stay open while you
work; to stop Jupyter, press Ctrl+C in it twice.

The notebook folder is yours: change the notebooks as you like; the
script and later upgrades never overwrite it. Besides the notebooks it
holds their `README.md` (a guide to them) and the test suite, in the
subfolder `tests`.

To use Sage without Jupyter, type `sage` (with the environment switched
on): it starts Sage's prompt, `sage:`; leave it with `quit` (or Ctrl+D).

### Testing the installation

Optional, but useful, and the first thing to do when something does not
work. Switch on the Sage environment first, as above.

**The platform report** runs the whole test suite, with the C++ engines
and in pure Python, and writes one file with the results and a
description of your system: the file to send when something does not
work. It takes 15–30 minutes. In the notebook folder (or in a clone of
the repository):

```bash
cd ~/vertex-algebra-notebooks
bash tests/platform_report.sh
```

The report is the file `platform_report_<date>_<time>.txt` in that
folder; its last lines say `ALL PASSED` or list what failed.

**The doctests alone**, the examples and tests of the documentation in
the files of the installed package (a few minutes; add `-p 4` after
`--long` for four processes):

```bash
python -m sage.doctest --long "$(python -c 'import vertex_algebras, os; print(os.path.dirname(vertex_algebras.__file__))')"/*.py
```

Near the end it should say `All tests passed!`. With `-p`, Sage may then
warn that `pytest-xdist` is not found; that warning is harmless. (Given
the package's folder instead of its files, Sage also runs pytest, which
finds no tests in this package and says `no tests ran`.)

**In a clone of the repository**, `tests/run_all.sh` runs the whole test
suite (about ten minutes; see "Development" below).

### Upgrading

**The package.** Run the script again, `bash install.sh` (download it
again first, to get its latest version): it installs the latest version
of the package and leaves everything else as it is. By hand:

```bash
source ~/miniforge3/bin/activate sage
pip install --upgrade --no-cache-dir sage-vertex-algebras
```

Restart the kernels of open notebooks (or Jupyter) afterwards. The
notebooks in your folder are not upgraded, since they may hold your
changes; copy the notebooks of the new version into a new folder, for
example

```bash
python -m vertex_algebras.examples ~/vertex-algebra-notebooks-new
```

`pip show sage-vertex-algebras` shows the installed version.

**Sage.** The simplest way to a new Sage version is a new environment:
remove the old one (in a terminal where it is not switched on), then run
the script again, which creates the environment with the latest Sage and
installs the package into it:

```bash
~/miniforge3/bin/conda env remove -n sage
bash install.sh
```

This downloads about 2 GB again; your notebook folder is not touched. To
keep the old environment while trying a new one, give the new one another
name instead: `bash install.sh --env sage-new`, then switch it on with
`source ~/miniforge3/bin/activate sage-new`. (Upgrading Sage inside the
environment with `conda update` works too, but conda can take long to
work out the changes, and afterwards the package must be compiled again,
since its C++ part is linked against Sage's libraries:
`pip install --force-reinstall --no-deps --no-cache-dir sage-vertex-algebras`.)

**conda.** Miniforge's conda does not need upgrading for this package.
To upgrade it anyway: `~/miniforge3/bin/conda update -n base conda`.

### Uninstalling

Remove as much as you like, in this order. None of these commands
removes your notebook folder: it holds your own changes, so delete it
yourself (`rm -rf ~/vertex-algebra-notebooks`) if you no longer want it.

**1. The package only**, keeping Sage:

```bash
source ~/miniforge3/bin/activate sage
pip uninstall sage-vertex-algebras
```

**2. Sage as well**: remove the whole `sage` environment (about 5 GB), in
a terminal where it is not switched on, and the packages conda keeps
after downloading them (several GB); other conda environments are kept:

```bash
~/miniforge3/bin/conda env remove -n sage
~/miniforge3/bin/conda clean --all
```

Sage also keeps a small folder with settings and its command history,
`~/.sage`; to remove it as well: `rm -rf ~/.sage`.

**3. conda as well**: remove Miniforge, with every environment in it, so
only if you use it for nothing else:

```bash
rm -rf ~/miniforge3 ~/.conda ~/.condarc
```

If you ever answered yes when Miniforge's installer asked whether to
initialise conda (the script never does), first run
`~/miniforge3/bin/conda init --reverse`, which removes conda's lines from
your shell settings. If the script used a conda that was installed before
(Anaconda or Miniconda), keep it, and stop at step 2.

**4. Everything else.** On macOS, Apple's Command Line Tools are used by
other programs too, so keeping them is usually best; they are removed
with `sudo rm -rf /Library/Developer/CommandLineTools`. On Windows,
`wsl --unregister Ubuntu` in PowerShell deletes the whole Linux system of
WSL, with all files in it (the notebook folder too); WSL itself is then
removed under Settings → Apps.

### Troubleshooting

Two things cause most problems:

- **Every new terminal starts outside the Sage environment.** Run
  `source ~/miniforge3/bin/activate sage` first in every new terminal,
  before `pip`, `sage` or `jupyter`; the prompt then begins with `(sage)`.
- **Jupyter must be the one in the Sage environment**, and the notebooks
  must run with the **SageMath** kernel, not "Python 3". Jupyter from
  another installation (Anaconda Navigator, a system Jupyter, VS Code with
  another Python) does not see the package.

Other hints:

- **Jupyter does not open in the browser.** Copy into the browser the
  address starting with `http://localhost:8888/` that the terminal
  prints, with its `token=` part. On Windows this is usually needed:
  select the address in the Ubuntu window and press Ctrl+Shift+C to copy
  it.
- **On Windows, the notebooks are slow to open or save.** Keep the
  notebook folder in the Linux home folder (`~`) rather than in the
  Windows folders under `/mnt/c`, which are much slower from WSL. In
  Windows' File Explorer, the Linux home folder is under "Linux" →
  "Ubuntu" → `home` → your Linux user name.
- **Options of the script.** `bash install.sh --help` lists them, for
  example `--notebooks FOLDER` for another notebook folder, or `--env
  NAME` for another environment name.
- **macOS with Homebrew.** If you also use Homebrew, check that FLINT and
  GMP come from the Sage environment: in the output of
  `otool -L "$(python -c 'import vertex_algebras._universal_engine as m; print(m.__file__)')"`,
  the `libflint` and `libgmp` lines should start with `@rpath/` or point
  into the environment.

If something else goes wrong, please
[open an issue](https://github.com/sage-vertex-algebras/vertexalgebras/issues) and
attach the platform report (see "Testing the installation" above). If the
installation itself failed, so that there is nothing to test, include
instead the whole output of `bash install.sh` (or, by hand, the output of
`sage --version` and `uname -sm` and the last 40 lines of the output of
`pip install`).

## A first example

The Virasoro algebra at central charge −22/5, its singular vector of
weight 4, and the quotient by it, the Lee–Yang minimal model:

```
sage: from vertex_algebras import UniversalVertexAlgebra, NormallyOrderedExpressions
sage: E.<L> = NormallyOrderedExpressions(QQ)
sage: Vir = UniversalVertexAlgebra(QQ, E, {('L', 'L'): [L.derivative(), 2*L, 0, -11/5]},
....:                              conformal_vector=L)
sage: L = Vir.gen('L')
sage: L.ope(L)                      # entry k: the coefficient of (z-w)^(-k-1)
[dL, 2*L, 0, -11/5]
sage: v = L.no(L) - 3/10*L.derivative(2)
sage: [L.mode(v, n) for n in (1, 2)]          # L_1 v = L_2 v = 0
[0, 0]
sage: Q = Vir.quotient([v])
sage: Q.character(12)                         # Rogers–Ramanujan
1 + q^2 + q^3 + q^4 + q^5 + 2*q^6 + 2*q^7 + 3*q^8 + 3*q^9 + 4*q^10 + 4*q^11 + O(q^12)
sage: Vir.zhu_algebra()(v)                    # roots 0, -1/5: the two modules
1/5*[L] + [L]^2
sage: Q.zhu_algebra_up_to(6).dimension()
2
```

For more examples, see the [notebooks](https://github.com/sage-vertex-algebras/vertexalgebras/tree/main/examples)
(their index:
[examples/README.md](https://github.com/sage-vertex-algebras/vertexalgebras/blob/main/examples/README.md)).

## Documentation

- The docstrings, with examples: e.g. `UniversalVertexAlgebra?` in Sage.
- The reference manual, built from them:
  https://sage-vertex-algebras.github.io/vertexalgebras/ (built from
  the repository, so it may describe features newer than the latest
  release; see the changelog). To build it
  yourself: `sphinx-build -b html doc doc/_build/html` (with the package
  installed; `doc/requirements.txt` lists what the build needs), then
  open `doc/_build/html/index.html`.
- The example notebooks in
  [`examples/`](https://github.com/sage-vertex-algebras/vertexalgebras/tree/main/examples),
  numbered in reading order from `01_getting_started.ipynb` (the index is
  [`examples/README.md`](https://github.com/sage-vertex-algebras/vertexalgebras/blob/main/examples/README.md)):
  the main families of vertex algebras, subalgebras, ideals and quotients,
  cosets, W-algebras, Zhu algebras, modules and morphisms, fusion and
  extensions, the OPE bootstrap, research examples (singular vectors in
  affine vertex algebras, the triplet algebras, Virasoro fusion at c = 0),
  and Zhu's C_2 algebra (`17_c2_algebras.ipynb`).

Computations run serially by default. `VertexAlgebraParallelism().set(n)`
(from `vertex_algebras`) lets the C++ engines use `n` threads for the
whole session; results do not depend on it.

## Development

- `tests/run_all.sh` runs the doctests and the test scripts;
  `tests/run_all.sh --fallback` runs the doctests in pure Python, and
  `VERTEX_ALGEBRAS_NO_ENGINE=1 tests/run_all.sh` runs everything without
  the C++ engines.
- `VERTEX_ALGEBRAS_MODE_SPLIT=0` makes the C++ engine of induced modules
  apply the modes of a normally ordered product in the old order, without
  the faster split by the commutator formula; it is a developer switch for
  comparing the two orders, and the guarantees of induced modules do not
  depend on it.
- `VERTEX_ALGEBRAS_INTERN=1` makes the C++ engine of induced modules over
  `QQ` store each distinct coefficient of its caches once, packed: for
  modules too large for memory (about 2.5 times less memory, about 15%
  slower). Results do not depend on it.

## Acknowledgements

The library started as a port of K. Thielemans' Mathematica package
OPEdefs [Thi1991]: its computation of the OPEs of composite fields follows
the algorithms of OPEdefs, described in [Thi1991] and in K. Thielemans'
thesis [Thi1995]. OPEdefs itself is not included. SW thanks K. Thielemans
for a kind and helpful exchange about OPEdefs.

CR and SW thank Sven Möller and David Ridout for helpful discussions.

CR’s research is supported by the Deutsche Forschungsgemeinschaft through
the Collaborative Research Centre 1624: Higher Structures, Moduli Spaces
and Integrability, project number 506632645.

### Use of AI

Almost all of the source code was written with Claude Code (Anthropic),
under the direction of the authors. The authors designed the API, chose
the constructions and algorithms to support and the examples to present,
and checked the results against the literature. Every function is tested
by doctests, and the computations are cross-checked between independent
implementations and against known results. A line-by-line human review of
the code is planned; it will progress slowly while features are still
being added.

### Software

The library is built on [SageMath](https://www.sagemath.org). Its C++
engines compute with [FLINT](https://flintlib.org) and
[GMP](https://gmplib.org); Gröbner bases in Zhu algebras come from
[Singular](https://www.singular.uni-kl.de) (Plural and Letterplace); lattice
vectors are enumerated with [PARI](https://pari.math.u-bordeaux.fr).

### Where the methods come from

- **Universal vertex algebras:** the OPE recursion of OPEdefs [Thi1991];
  freely generated vertex algebras, their PBW bases and Jacobi identities
  [DSK2005].
- **Lie superalgebras:** the contragredient construction and the
  classification [Kac1977]; root systems [FSS1996]; invariant forms
  normalised as in the tables of [KW2004]; sl₂-triples by Morozov's lemma
  [CM1993, §3.3].
- **Affine vertex algebras and ghost systems:** Sugawara and ghost
  conformal vectors [KRW2003].
- **Lattice vertex algebras:** construction and cocycles [Kac1998,
  5.4–5.5]; their simple modules [Don1993], [DLM1997]; weight spaces by
  Fincke–Pohst enumeration [FP1985].
- **Ideals and quotients:** normal forms [KK2023]; overlap checks by the
  diamond lemma [Ber1978].
- **Morphisms:** the universal property of lattice vertex algebras
  [LL2004, §6.5].
- **W-algebras:** the quantum Hamiltonian reduction [KRW2003], [KW2004],
  [DSK2006]; the reduction of highest weight modules [Ara2005], [Ara2007].
- **Zhu algebras:** [Zhu1996], [FZ1992]; half-integer weights [KW1994];
  H-twisted Zhu algebras [DSK2006]; higher Zhu algebras [DLM1998] in the
  model of [He2017], with the caveat of [BVY2019].
- **C_2 algebras:** [Zhu1996]; the Poisson structure [Li2005]; the
  associated variety [Ara2012]; arc spaces [BMS2013] and classical
  freeness [vEH2021].
- **Modules:** induced modules [Zhu1996], [DLM1998]; module criteria
  [Li1996]; homomorphisms from the vacuum module [Li1994]; spectral flow
  [Li1997].
- **Fusion products:** the Nahm–Gaberdiel–Kausch algorithm [Nah1994],
  [GK1996], with the coproduct formulas of [KR2019]; the fusion rules of
  lattice vertex algebras [DL1993].
- **Extensions:** projective covers from [DLM1998], [He2017]; Ext¹ from a
  presentation [Wei1994, §3.4]; idempotents and Cartan invariants of
  finite-dimensional algebras [CR1962, §54], [Ben1991, §1.7].
- **OPE bootstrap:** Jacobi identities of OPEs [Thi1991], [KW1991],
  [BFKNRV1991]; the W₃ algebra [Zam1985].

### References

- [Ara2005] T. Arakawa, *Representation theory of superconformal algebras
  and the Kac–Roan–Wakimoto conjecture*, Duke Math. J. 130 (2005), 435–478,
  [arXiv:math-ph/0405015](https://arxiv.org/abs/math-ph/0405015),
  [doi:10.1215/S0012-7094-05-13032-0](https://doi.org/10.1215/S0012-7094-05-13032-0).
- [Ara2007] T. Arakawa, *Representation theory of W-algebras*, Invent.
  Math. 169 (2007), 219–320, [arXiv:math/0506056](https://arxiv.org/abs/math/0506056),
  [doi:10.1007/s00222-007-0046-1](https://doi.org/10.1007/s00222-007-0046-1).
- [Ara2012] T. Arakawa, *A remark on the C_2-cofiniteness condition on
  vertex algebras*, Math. Z. 270 (2012), 559–575,
  [arXiv:1004.1492](https://arxiv.org/abs/1004.1492),
  [doi:10.1007/s00209-010-0812-4](https://doi.org/10.1007/s00209-010-0812-4).
- [Ben1991] D. J. Benson, *Representations and cohomology I*, Cambridge
  Stud. Adv. Math. 30, Cambridge University Press (1991),
  [doi:10.1017/CBO9780511623615](https://doi.org/10.1017/CBO9780511623615).
- [Ber1978] G. M. Bergman, *The diamond lemma for ring theory*, Adv. Math.
  29 (1978), 178–218,
  [doi:10.1016/0001-8708(78)90010-5](https://doi.org/10.1016/0001-8708(78)90010-5).
- [BFKNRV1991] R. Blumenhagen, M. Flohr, A. Kliem, W. Nahm, A. Recknagel,
  R. Varnhagen, *W-algebras with two and three generators*, Nuclear Phys. B
  361 (1991), 255–289,
  [doi:10.1016/0550-3213(91)90624-7](https://doi.org/10.1016/0550-3213(91)90624-7).
- [BMS2013] C. Bruschek, H. Mourtada, J. Schepers, *Arc spaces and the
  Rogers–Ramanujan identities*, Ramanujan J. 30 (2013), 9–38,
  [arXiv:1101.4950](https://arxiv.org/abs/1101.4950),
  [doi:10.1007/s11139-012-9401-y](https://doi.org/10.1007/s11139-012-9401-y).
- [BVY2019] K. Barron, N. Vander Werf, J. Yang, *Higher level Zhu algebras
  and modules for vertex operator algebras*, J. Pure Appl. Algebra 223
  (2019), 3295–3317, [arXiv:1710.04767](https://arxiv.org/abs/1710.04767),
  [doi:10.1016/j.jpaa.2018.11.002](https://doi.org/10.1016/j.jpaa.2018.11.002).
- [CM1993] D. H. Collingwood, W. M. McGovern, *Nilpotent orbits in
  semisimple Lie algebras*, Van Nostrand Reinhold (1993); CRC Press
  (2017), [doi:10.1201/9780203745809](https://doi.org/10.1201/9780203745809).
- [CR1962] C. W. Curtis, I. Reiner, *Representation theory of finite
  groups and associative algebras*, Interscience (1962); AMS Chelsea
  (2006), [doi:10.1090/chel/356](https://doi.org/10.1090/chel/356).
- [Don1993] C. Dong, *Vertex algebras associated with even lattices*, J.
  Algebra 161 (1993), 245–265,
  [doi:10.1006/jabr.1993.1217](https://doi.org/10.1006/jabr.1993.1217).
- [DL1993] C. Dong, J. Lepowsky, *Generalized vertex algebras and relative
  vertex operators*, Birkhäuser, Boston (1993),
  [doi:10.1007/978-1-4612-0353-7](https://doi.org/10.1007/978-1-4612-0353-7).
- [DLM1997] C. Dong, H. Li, G. Mason, *Regularity of rational vertex
  operator algebras*, Adv. Math. 132 (1997), 148–166,
  [arXiv:q-alg/9508018](https://arxiv.org/abs/q-alg/9508018),
  [doi:10.1006/aima.1997.1681](https://doi.org/10.1006/aima.1997.1681).
- [DLM1998] C. Dong, H. Li, G. Mason, *Vertex operator algebras and
  associative algebras*, J. Algebra 206 (1998), 67–96,
  [arXiv:q-alg/9612010](https://arxiv.org/abs/q-alg/9612010),
  [doi:10.1006/jabr.1998.7425](https://doi.org/10.1006/jabr.1998.7425).
- [DSK2005] A. De Sole, V. G. Kac, *Freely generated vertex algebras and
  non-linear Lie conformal algebras*, Comm. Math. Phys. 254 (2005),
  659–694, [arXiv:math-ph/0312042](https://arxiv.org/abs/math-ph/0312042),
  [doi:10.1007/s00220-004-1245-x](https://doi.org/10.1007/s00220-004-1245-x).
- [DSK2006] A. De Sole, V. G. Kac, *Finite vs affine W-algebras*, Jpn. J.
  Math. 1 (2006), 137–261,
  [arXiv:math-ph/0511055](https://arxiv.org/abs/math-ph/0511055),
  [doi:10.1007/s11537-006-0505-2](https://doi.org/10.1007/s11537-006-0505-2).
- [FP1985] U. Fincke, M. Pohst, *Improved methods for calculating vectors
  of short length in a lattice, including a complexity analysis*, Math.
  Comp. 44 (1985), 463–471,
  [doi:10.1090/S0025-5718-1985-0777278-8](https://doi.org/10.1090/S0025-5718-1985-0777278-8).
- [FSS1996] L. Frappat, A. Sciarrino, P. Sorba, *Dictionary on Lie
  superalgebras* (1996), [arXiv:hep-th/9607161](https://arxiv.org/abs/hep-th/9607161).
- [FZ1992] I. B. Frenkel, Y. Zhu, *Vertex operator algebras associated to
  representations of affine and Virasoro algebras*, Duke Math. J. 66
  (1992), 123–168,
  [doi:10.1215/S0012-7094-92-06604-X](https://doi.org/10.1215/S0012-7094-92-06604-X).
- [GK1996] M. R. Gaberdiel, H. G. Kausch, *Indecomposable fusion
  products*, Nuclear Phys. B 477 (1996), 293–318,
  [arXiv:hep-th/9604026](https://arxiv.org/abs/hep-th/9604026),
  [doi:10.1016/0550-3213(96)00364-1](https://doi.org/10.1016/0550-3213(96)00364-1).
- [He2017] X. He, *Higher level Zhu algebras are subquotients of universal
  enveloping algebras*, J. Algebra 491 (2017), 265–279,
  [arXiv:1712.05671](https://arxiv.org/abs/1712.05671),
  [doi:10.1016/j.jalgebra.2017.08.014](https://doi.org/10.1016/j.jalgebra.2017.08.014).
- [Kac1977] V. G. Kac, *Lie superalgebras*, Adv. Math. 26 (1977), 8–96,
  [doi:10.1016/0001-8708(77)90017-2](https://doi.org/10.1016/0001-8708(77)90017-2).
- [Kac1998] V. G. Kac, *Vertex algebras for beginners*, 2nd ed., Univ.
  Lecture Ser. 10, AMS (1998),
  [doi:10.1090/ulect/010](https://doi.org/10.1090/ulect/010).
- [KK2023] R. A. Kozlov, P. S. Kolesnikov, *The Gröbner–Shirshov bases
  method for vertex algebras*, J. Math. Sci. 296 (2026), 217–230,
  [arXiv:2312.01670](https://arxiv.org/abs/2312.01670),
  [doi:10.1007/s10958-026-08246-0](https://doi.org/10.1007/s10958-026-08246-0).
- [KR2019] S. Kanade, D. Ridout, *NGK and HLZ: fusion for physicists and
  mathematicians*, in: Affine, vertex and W-algebras, Springer INdAM Ser.
  37 (2019), 135–181, [arXiv:1812.10713](https://arxiv.org/abs/1812.10713),
  [doi:10.1007/978-3-030-32906-8_7](https://doi.org/10.1007/978-3-030-32906-8_7).
- [KRW2003] V. G. Kac, S.-S. Roan, M. Wakimoto, *Quantum reduction for
  affine superalgebras*, Comm. Math. Phys. 241 (2003), 307–342,
  [arXiv:math-ph/0302015](https://arxiv.org/abs/math-ph/0302015),
  [doi:10.1007/s00220-003-0926-1](https://doi.org/10.1007/s00220-003-0926-1).
- [KW1991] H. G. Kausch, G. M. T. Watts, *A study of W-algebras using
  Jacobi identities*, Nuclear Phys. B 354 (1991), 740–768,
  [doi:10.1016/0550-3213(91)90375-8](https://doi.org/10.1016/0550-3213(91)90375-8).
- [KW1994] V. G. Kac, W. Wang, *Vertex operator superalgebras and their
  representations*, Contemp. Math. 175 (1994), 161–191,
  [arXiv:hep-th/9312065](https://arxiv.org/abs/hep-th/9312065),
  [doi:10.1090/conm/175/01843](https://doi.org/10.1090/conm/175/01843).
- [KW2004] V. G. Kac, M. Wakimoto, *Quantum reduction and representation
  theory of superconformal algebras*, Adv. Math. 185 (2004), 400–458,
  [arXiv:math-ph/0304011](https://arxiv.org/abs/math-ph/0304011),
  [doi:10.1016/j.aim.2003.12.005](https://doi.org/10.1016/j.aim.2003.12.005);
  corrigendum, Adv. Math. 193 (2005), 453–455,
  [doi:10.1016/j.aim.2005.01.001](https://doi.org/10.1016/j.aim.2005.01.001).
- [Li1994] H. Li, *Symmetric invariant bilinear forms on vertex operator
  algebras*, J. Pure Appl. Algebra 96 (1994), 279–297,
  [doi:10.1016/0022-4049(94)90104-X](https://doi.org/10.1016/0022-4049(94)90104-X).
- [Li1996] H. Li, *Local systems of vertex operators, vertex superalgebras
  and modules*, J. Pure Appl. Algebra 109 (1996), 143–195,
  [arXiv:hep-th/9406185](https://arxiv.org/abs/hep-th/9406185),
  [doi:10.1016/0022-4049(95)00079-8](https://doi.org/10.1016/0022-4049(95)00079-8).
- [Li1997] H. Li, *The physics superselection principle in vertex operator
  algebra theory*, J. Algebra 196 (1997), 436–457,
  [doi:10.1006/jabr.1997.7126](https://doi.org/10.1006/jabr.1997.7126);
  based on the first part of the preprint [arXiv:q-alg/9504026](https://arxiv.org/abs/q-alg/9504026),
  whose numbering differs.
- [Li2005] H. Li, *Abelianizing vertex algebras*, Comm. Math. Phys. 259
  (2005), 391–411, [arXiv:math/0409140](https://arxiv.org/abs/math/0409140),
  [doi:10.1007/s00220-005-1348-z](https://doi.org/10.1007/s00220-005-1348-z).
- [LL2004] J. Lepowsky, H. Li, *Introduction to vertex operator algebras
  and their representations*, Progr. Math. 227, Birkhäuser (2004),
  [doi:10.1007/978-0-8176-8186-9](https://doi.org/10.1007/978-0-8176-8186-9).
- [Nah1994] W. Nahm, *Quasi-rational fusion products*, Internat. J.
  Modern Phys. B 8 (1994), 3693–3702,
  [arXiv:hep-th/9402039](https://arxiv.org/abs/hep-th/9402039),
  [doi:10.1142/S0217979294001597](https://doi.org/10.1142/S0217979294001597).
- [Thi1991] K. Thielemans, *A Mathematica package for computing operator
  product expansions*, Internat. J. Modern Phys. C 2 (1991), 787–798,
  [doi:10.1142/S0129183191001001](https://doi.org/10.1142/S0129183191001001).
- [Thi1995] K. Thielemans, *An algorithmic approach to operator product
  expansions, W-algebras and W-strings*, PhD thesis, KU Leuven (1995),
  [arXiv:hep-th/9506159](https://arxiv.org/abs/hep-th/9506159).
- [vEH2021] J. van Ekeren, R. Heluani, *Chiral homology of elliptic curves
  and the Zhu algebra*, Comm. Math. Phys. 386 (2021), 495–550,
  [arXiv:1804.00017](https://arxiv.org/abs/1804.00017),
  [doi:10.1007/s00220-021-04026-w](https://doi.org/10.1007/s00220-021-04026-w).
- [Wei1994] C. A. Weibel, *An introduction to homological algebra*,
  Cambridge Stud. Adv. Math. 38, Cambridge University Press (1994),
  [doi:10.1017/CBO9781139644136](https://doi.org/10.1017/CBO9781139644136).
- [Zam1985] A. B. Zamolodchikov, *Infinite additional symmetries in
  two-dimensional conformal quantum field theory*, Theoret. and Math. Phys.
  65 (1985), 1205–1213,
  [doi:10.1007/BF01036128](https://doi.org/10.1007/BF01036128).
- [Zhu1996] Y. Zhu, *Modular invariance of characters of vertex operator
  algebras*, J. Amer. Math. Soc. 9 (1996), 237–302,
  [doi:10.1090/S0894-0347-96-00182-8](https://doi.org/10.1090/S0894-0347-96-00182-8).

## Authors and licence

Christopher Raymond and Simon Wood. Copyright (C) 2026 Cardiff University and
University of Hamburg.

Licensed under the GNU General Public License, version 2 or later
(GPL-2.0-or-later); see
[LICENSE](https://github.com/sage-vertex-algebras/vertexalgebras/blob/main/LICENSE).

To cite the package, see
[CITATION.cff](https://github.com/sage-vertex-algebras/vertexalgebras/blob/main/CITATION.cff)
(GitHub's "Cite this repository").
