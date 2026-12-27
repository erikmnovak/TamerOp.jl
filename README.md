# TamerOp

Toolkit for Algebraic Module Encodings over $\mathbb{R}^n$ and Other Posets.

[Documentation](https://tamerop.com/) ·
[Installation](#install-tamerop) ·
[Using TamerOp](https://tamerop.com/collections/using.html) ·
[Coding agents](agent/README.md) ·
[Benchmark results](https://tamerop.com/benchmarks/index.html)

TamerOp is a Julia library for studying persistence modules: vector spaces
attached to parameters, with linear maps describing how their vectors change
as the parameters increase. A **finite encoding** describes such a module
using spaces and maps on a finite partially ordered set of labels, together
with an assignment from the original parameters to those labels. We can use
this finite encoding to recover spaces and maps, compare modules, and compute
invariants and algebraic constructions.

The project began with Ezra Miller's
[Homological algebra of modules over posets](https://arxiv.org/abs/2008.00063).
Its theory of *tameness* explains when a module admits these finite descriptions.
TamerOp connects this algebra with computations starting from points, images,
graphs and filtered complexes. You can also start with a
[Fringe presentation](#start-with-a-fringe-presentation), an
[SCC2020 presentation](#start-with-an-scc2020-presentation) or a
[finite encoding](#save-and-reopen-a-finite-encoding).
The [Using TamerOp overview](https://tamerop.com/collections/using.html)
shows how those inputs lead to finite encodings and the questions we can ask
of them.

## Install TamerOp

Use Julia 1.12 or a later Julia 1.x release. At the Julia prompt, create a
directory for your analysis and install the registered release of TamerOp
from Julia's General registry.

```julia
import Pkg

workdir = joinpath(homedir(), "tamerop-work")
mkpath(workdir)
cd(workdir)
Pkg.activate(workdir)
Pkg.add("TamerOp")
```

Run `Pkg.status("TamerOp")` to see which version you installed. The registered
release supports the SCC2020, Fringe and Fenc examples below. Julia also
installs Z3, which TamerOp uses to check polynomial conditions on real grades.

Keep `Project.toml` and `Manifest.toml` with your code. In a new Julia
session, the following commands reopen the environment and restore the
recorded package versions.

```julia
import Pkg
cd(joinpath(homedir(), "tamerop-work"))
Pkg.activate(".")
Pkg.instantiate()
```

The [installation guide](https://tamerop.com/start/install.html) covers Julia
setup, plotting packages and notebooks. If you need an unreleased feature,
you can [try the development version](#try-the-development-version) in a
separate environment.

## Your first computation

A small image gives us a hole whose lifetime we can see by hand:

```julia
import TamerOp as OP

values = [0 0 0;
          0 5 0;
          0 0 0]

diagram = OP.cubical_persistence(values)
println(OP.finite_intervals(diagram; dim=1))
```

The result is:

```text
[(0, 5)]
```

Each matrix entry gives the appearance value of a square. At parameter `0`,
the eight outer squares form a ring. At parameter `5`, the central square
fills its hole. The interval `[0,5)` records that one-dimensional homology class.
Here `dim=1` asks about loops around holes; `dim=0` asks about connected
components. This calculation uses coefficients in F₂, the field with two
elements.

The [ring lesson](https://tamerop.com/tutorials/ring.html) follows the squares and
their barcode as the parameter changes. Continue with
[finite encodings](https://tamerop.com/finite_encodings.html) to see how we retain
spaces and maps when several parameters vary, or use the
[API reference](https://tamerop.com/collections/api.html) to look up an operation.

If you work with a coding agent, the [agent guide](agent/README.md) gives it
task examples, local API lookup and an optional skill for Codex or Claude Code.
The guide and its runnable examples accompany the package, so an agent can
read the instructions for the version used by your analysis.

## Start with a Fringe presentation

A `.fringe` file assigns a region to each column and row of a matrix.
At a grade `p`, keep the rows and columns whose regions contain `p`.
Their column span gives the space at `p`.

```julia
using TamerOp

doc = read_fringe(IOBuffer("""
fringe
field Q
parameters t

region born = t >= 0
region alive = t < 2

columns born
rows alive

matrix dense
1
"""))
enc = encode(doc)
@assert rank_map(enc, (0,), (3//2,)) == 1
@assert rank_map(enc, (0,), (2,)) == 0
```

Here `t` names the parameter. The file names the two regions `born` and
`alive`. The column appears at 0 and the row disappears at 2, so the space
has dimension one precisely on `[0, 2)`. To read the same presentation from
disk, use `read_fringe("interval.fringe")` or `load_data("interval.fringe")`.

Use `rank_map(doc, p, q)` for a single map rank without building the encoding.
To [save a presentation](FRINGE.md#writing-a-computed-presentation) computed
with `stage=:fringe` or `stage=:flange`, pass it to `write_fringe(path, H)`.
The [Fringe guide](FRINGE.md) also covers [integer lattices](FRINGE.md#integer-grades),
[finite posets](FRINGE.md#finite-grades) and [a chain of 20,000 vertices](FRINGE.md#a-chain-of-20000-vertices).

## Start with an SCC2020 presentation

For a presentation with rows numbered from 1, use
`S = read_scc("presentation.scc")` and `enc = encode(S)`. Here is a complete
example with two generators over the field with two elements.

```julia
using TamerOp

S = read_scc(IOBuffer("""
scc2020
2
2 2 0
2 1 ; 1 2
3 1 ; 1
0 1 ;
1 0 ;
"""))
enc = encode(S)
@assert rank_map(enc, (1, 1), (1, 1)) == 2
@assert rank_map(enc, (1, 1), (2, 1)) == 1
@assert rank_map(enc, (1, 1), (3, 1)) == 0
```

The last two lines give the births of the generators. Both are present
at `(1, 1)`. The first relation identifies them at `(2, 1)`. The second
kills their common class at `(3, 1)`. Each rank counts independent classes
from `(1, 1)` that survive at the target grade.

The [SCC2020 guide](SCC2020.md) covers graded chain complexes, coefficient
fields, exact grades, querying large inputs and writing files.

## Save and reopen a finite encoding

A [Fenc file](FENC.md) keeps the assignment from parameter values to labels
together with the spaces and maps on those labels. For the planar presentation
`S` above, the following calculation keeps the generator and relation grades
and computes maps as needed.

```julia
import TamerOp.Advanced as A

write_fenc("plane.fenc", S)
doc = read_fenc("plane.fenc")
@assert describe(doc).vertices == 6
@assert rank_map(doc, (1, 1), (2, 1)) == 1
enc = encode(doc)
@assert A.dim_at(enc, (1, 1)) == 2
@assert size(A.structure_map(enc, (1, 1), (2, 1))) == (1, 2)
```

The matrix has two columns for the two classes at `(1, 1)` and one row
for their common class at `(2, 1)`. These queries leave the rest of the
diagram implicit. You can also [express a vector in the original generators](FENC.md#work-in-the-original-generators)
or [find the grades with a given label](FENC.md#which-grades-have-a-given-label).

For an encoding you have already computed, use `write_fenc(path, enc)`.
For a [native grid](FENC.md#save-a-native-grid) this preserves the source
intervals, the order on each coordinate and exact algebraic thresholds.
The [Fenc guide](FENC.md) explains which classifiers the writer supports,
how to [query a label](FENC.md#query-an-encoding) and when a calculation
requires [expanding the target](FENC.md#validation-and-size-limits).

## When do two peaks join?

Suppose three observations agree in their first two angles. The two with the
highest density scores have third angles of 359° and 1°. At a radius of 1°
we can connect them through the observation at 0° if we lower the density
cutoff. At a radius of 2° we can connect them directly.

```julia
import TamerOp as OP

cloud = OP.PointCloud([10 20 359; 10 20 1; 10 20 0])
h = OP.component_filtration(cloud; periods=(360,360,360), scores=[9,9,4],
                            cutoffs=[9,4], radii=[1,2])
@assert OP.component_members(h; grade=(4,1), component=1) == [1,2,3]
@assert OP.component_map(h; source=(9,1), target=(4,1)) == [1,1]
@assert OP.merge_grades(h; peaks=(1,2)) == [(4,1), (9,2)]

p = OP.project_components(h; coordinates=(1,2))
g = OP.grade_index(h, (9,1))
@assert OP.Advanced.component(p.morphism, g) == [1 1]
```

A grade is a pair `(cutoff, radius)`. The two minimal merger grades are
incomparable because each relaxes a different constraint. Forgetting the
third angle already identifies the two peaks at `(9,1)`. The two columns of
the projection matrix show where their classes go. Use `OP.component_module(h)`
for the full H₀ module or `OP.h0_presentation(h)` for its minimal presentation
on this grid. For an irregular sample, pass `grades=[...]` in place of both
axes. Merger grades are minimal among the grades you supply.

## Try the development version

Development takes place on `main`. To try an [unreleased change](CHANGELOG.md)
without changing the packages in `tamerop-work`, start a fresh Julia session
and use a separate folder.

```julia
import Pkg
Pkg.activate(joinpath(homedir(), "tamerop-dev"))
Pkg.add(url="https://github.com/erikmnovak/TamerOp.jl", rev="main")
Pkg.status("TamerOp")
```

The status now shows the repository URL and `#main`. Updating TamerOp in
this environment follows the development branch.

## The three repositories

| Repository | What lives there |
| --- | --- |
| **TamerOp.jl** (this repository) | The Julia library, its tests and package metadata. |
| [TamerOp-site](https://github.com/erikmnovak/TamerOp-site/blob/main/README.md) | The lessons, guides, figures and sources for [tamerop.com](https://tamerop.com/). |
| [TamerOp-benchmarks](https://github.com/erikmnovak/TamerOp-benchmarks/blob/main/README.md) | Executable comparisons, frozen inputs and results used in the benchmark reports. |

For questions and examples, use [Discussions](https://github.com/erikmnovak/TamerOp.jl/discussions).
Report bugs or propose changes in [Issues](https://github.com/erikmnovak/TamerOp.jl/issues),
identifying the project concerned. The [contributor guide](CONTRIBUTING.md)
explains how to propose a library change and check it. Contributions to lessons
and benchmarks have their own short guides in the corresponding repositories.

## Releases and citation

[CHANGELOG.md](CHANGELOG.md) describes changes to the library, and
[RELEASING.md](RELEASING.md) documents the maintainer's release procedure.
TamerOp is distributed under the [MIT license](LICENSE).

If TamerOp contributes to your research, cite **Erik Novak, TamerOp.jl: Toolkit
for Algebraic Module Encodings over R^n and Other Posets**, with the
[repository URL](https://github.com/erikmnovak/TamerOp.jl) and the version or Git
commit used. [CITATION.cff](CITATION.cff) supplies the citation metadata for
GitHub's **Cite this repository** menu. Keep the analysis environment's
`Project.toml` and `Manifest.toml` with your results so others can recover its
dependency versions.
