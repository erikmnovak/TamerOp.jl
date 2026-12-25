# Saving and using a finite encoding

A finite encoding specifies a poset of grades $Q$, a finite poset of labels
$P$, an order preserving map $\pi:Q\to P$ and a diagram $N$ of vector spaces
and linear maps on $P$. The map $\pi$ is the **classifier**. At a grade $x$
the module has space $N(\pi(x))$. For $x \leq y$ its structure map is the map
from $\pi(x)$ to $\pi(y)$ in $N$.

Use [Fenc](https://github.com/erikmnovak/fenc-format) to keep all four
components. Use [Fringe](FRINGE.md) to keep a presentation by the image of
a matrix. In particular, a finite Fringe file describes a module on $P$.
We need the classifier as well to answer questions about the original grades.

## Query an encoding

Consider the interval $[0,2)$. The three labels distinguish grades before,
inside and after the interval. The cuts specify exactly where the label changes.

```julia
using TamerOp
import TamerOp.Advanced as A

doc = read_fenc(IOBuffer("""
fenc
field Q
parameters t

target
vertices before inside after
relations 2
  before inside
  inside after

classifier cuts
axis t >= 0 >= 2
labels before inside after

diagram matrices
dimensions 0 1 0
maps 0
"""))

@assert A.locate(doc, (0,)) == "inside"
@assert A.locate(doc, (2,)) == "after"
@assert A.dim_at(doc, "inside") == 1
@assert rank_map(doc, (0,), (3//2,)) == 1
@assert rank_map(doc, (0,), (2,)) == 0
```

Each cover has a zero space at one end, so the diagram needs no matrix
records. In general, `A.structure_map(doc, x, y)` returns the matrix for
ordered **grades**. Its columns correspond to the basis at the source
and its rows to the basis at the target.

For **labels** use `A.structure_map(doc; source=a, target=b)` or
`rank_map(doc; source=a, target=b)`. In the
[bridge example](https://github.com/erikmnovak/fenc-format/blob/main/examples/finite/bridge.fenc)
the only strict comparisons of grades are $p<q$ and $r<s$. Their labels
are $a<b$ and $b<c$. The diagram has a map from $a$ to $c$ by composition.
Asking for a map from $p$ to $s$ raises an error because those grades are
incomparable. The same check applies if two incomparable grades share a label.

After `enc = encode(doc)`, use positional arguments for source grades and
keywords for target vertex numbers. Here grade `(0,)` has label `inside`,
which is vertex 2. The map from grade 0 to grade 2 has one column and no
rows because the interval has ended.

```julia
enc = encode(doc)
@assert A.locate(encoding_map(enc), (0,)) == 2
@assert A.dim_at(enc, (0,)) == A.dim_at(enc; vertex=2) == 1
B = A.structure_map(enc, (0,), (2,))
@assert B == A.structure_map(enc; source=2, target=3)
@assert size(B) == (0, 1)
@assert rank_map(enc, (0,), (2,)) == 0
@assert !describe(enc).materialized
```

For a finite source with numbered grades, `A.dim_at(enc, 2)` asks for the
space at source vertex 2. The classifier could send it to target vertex 1.
Use `A.dim_at(enc; vertex=2)` for target vertex 2. On the document itself,
`A.dim_at(doc, "inside")` uses the label as written in the file.

To request every dimension or construct the whole diagram, use

```julia
@assert dimensions(enc) == [0, 1, 0]
M = encoding_module(enc)
```

The same order on grades applies to `rank_map(enc, x, y)` and
`rank_map(M, encoding_map(enc), x, y)`. To check a pair before asking
for its rank, use `A.check_rank_query_points(encoding_map(enc), x, y)`.
The report gives the two vertex numbers when both lookups succeed.
If the grades are incomparable, `valid` is false even when the vertex
numbers agree. For a finite source, `parameter_dim` is `nothing`. Query
one vertex at a time with `A.locate(pi, vertex)`. A matrix of coordinates
requires a source with coordinate axes.

An `A.EncodingMap(Q, P, labels)` can serve directly as the classifier.
Its grades are the numbered vertices of `Q`. The entry `labels[i]` gives
the vertex of `P` assigned to vertex `i`. `A.check_encoding_result(enc)`
checks that the classifier and diagram have the same target. For a
composition it also checks the intermediate order and verifies that each
cover maps to an ordered pair. The two labels in the pair can coincide.

On the document, labels are names, integers starting at 1 or pairs of
cell indices. On an `EncodingResult`, the usual vertex interface uses
integers starting at 1. Named vertices follow declaration order. Pairs
follow lexicographic order. In a Fenc grid the last coordinate changes
fastest. In a native TamerOp grid the first coordinate changes fastest.
When the reader recovers a native grid, it translates the vertex numbers
for dimensions and both endpoints of each map. The file keeps its original
numbering. For example, on a grid of size `(2, 4)`, cell `(2, 1)` has number
5 in the file and number 2 in the native grid. To compare two encodings,
query the same grades in each.

### Products of intervals

Suppose a radius increases from zero and an integer level decreases from
seven. The following classifier has four cells.

```text
fenc product
field Q
parameter r real [0,inf)
parameter k integer (-inf,7] descending

target cells
classifier cuts
axis r >= root[2](-2,0,1)
axis k <= 5

diagram constant 1
```

The grade $(1,7)$ precedes $(2,5)$ because $1 \leq 2$ and $7 \geq 5$.
The grades $(1,5)$ and $(2,7)$ are incomparable. The grade $(1,8)$ lies
outside the source, as does $(1,5.5)$. A query on the document rejects
either grade. Inspect `describe(doc).parameters` for the bounds, which
endpoints belong to each interval and the direction of each coordinate.

The first cut is at $\sqrt{2}$. The coefficients in `root[2](-2,0,1)`
give the polynomial $-2+t^2$ in increasing powers of $t$. The index
selects its second distinct real root in increasing numerical order.
TamerOp compares these values exactly. A floating point query uses the
exact value of the supplied number, so a rounded approximation to a root
can lie on a different side of the cut.

## Write an encoding

```julia
write_fenc("interval.fenc", enc)
saved = read_fenc("interval.fenc")
@assert rank_map(saved, (0,), (1,)) == 1
```

Both file functions also accept streams. `load_data("interval.fenc")`
returns a document. `inspect_data_file` reads the source domain and field
from the header. Use `describe(saved)` or `fenc_summary(saved)` for the classifier, diagram and
target size.

| Argument to `write_fenc` | What the file records |
| --- | --- |
| A Fenc document or its unchanged encoding | The original records, including names, intermediate assignments, choices of bases and contracted steps. |
| A finite `PModule` | The identity classifier on its poset, dimensions and cover maps. A constant diagram can use a single dimension. |
| A finite `FringeModule` | The identity classifier and the finite Fringe presentation. |
| An encoding with a supported classifier | The original source, the finite target and the classifier, with the module on that target. |
| A planar SCC2020 presentation | The quotient construction described below. |

The writer handles finite tables, lattice and real cuts, and polynomial
regions. Finite tables and cuts can have successive assignments. A polynomial
case describes a region by a formula. Exactly one case must hold at each
grade. Different cases can select the same label.

The native polyhedral encoder requires closed generator pieces. If a rational
`PLFringe` has a strict inequality, write it with `write_fringe` and use
`encode(read_fringe(path))`. This uses the polynomial formulas, including
the strict boundary. The resulting encoding can be saved with `write_fenc`.

The supported coefficient fields are the rationals and prime fields.
The field has no effect on the interpretation of a grade.

### Save a coarsened encoding

Suppose the classifier assigns grade $x$ to vertex $\pi(x)$ of $P$.
If `coarsen` assigns vertex $i$ of $P$ to vertex $g(i)$ of a new poset,
the new classifier sends $x$ to $g(\pi(x))$. We can still query the same
grades. Their order is the order in the original source.

```julia
coarse = coarsen(enc)
buf = IOBuffer()
write_fenc(buf, coarse)
reopened = encode(read_fenc(seekstart(buf)))
@assert A.structure_map(reopened, (0,), (1,)) == A.structure_map(coarse, (0,), (1,))
@assert rank_map(reopened, (0,), (2,)) == 0
```

The file records the new target and the diagram in its new bases.
When a label assignment follows a table or cuts, `through` can retain each
intermediate assignment, including vertices that no grade reaches.
The interval reduction below composes these assignments into runs.
A constant reduction needs only the final label. For polynomial regions
the interval reduction keeps each formula and changes the label it selects.
For a planar image the original quotient determines the classifier. The writer records
the assignment of cells to image vertices using cuts, so the new diagram
can be read without the original quotient. For `joins`, only thresholds
where a generator or relation enters can change the assigned vertex.

Composition needs no representative grades. If you request them,
`encoding_representatives(coarse)` returns one original grade per final
vertex when available. A named grade stays a string. An unused intermediate
vertex can share a final vertex with one that has a representative.

For a single vertex use `A.encoding_representative(enc, i)`. It searches
compact assignments as intervals and solves polynomial conditions exactly.
An empty fiber gives `nothing`. Use `A.encoding_requirements(enc)`
to inspect the number of source cells when known, the number of target
vertices, the expansion limit and the route used by `coarsen`.

One label suffices for a constant diagram, even on a disconnected source.
TamerOp recognizes three ways the file can establish this.

- `diagram constant` gives the dimension directly.
- A diagram of matrices has the same dimension everywhere and every
  cover map is the identity. Equal dimensions alone would allow zero maps.
- A Fringe presentation has the same active rows and columns everywhere.
  Its image therefore has the same basis at every vertex. The dimension
  is the rank of that fixed submatrix.

The reduction preserves the order of a finite source and the bounds and
directions of a product. For a planar quotient on cells, `coarsen` uses
the joins of the grades of generators and relations.

On a chain a Fringe presentation can change only where a column becomes
active or a row ceases to be active. Consider an interval supported on
grades 2 through 150 billion in a chain of 200 billion grades.

```julia
interval = encode(read_fenc(IOBuffer("""
    fenc finite
    field Q
    vertices 200000000000
    relations chain
    target source
    classifier identity
    diagram fringe
    region born = up(2)
    region alive = down(150000000000)
    columns born
    rows alive
    matrix identity
    """)))
plan = A.encoding_requirements(interval)
@assert plan.coarsening === :chain && plan.coarsened_vertices == 3
short = coarsen(interval)
@assert rank_map(short,2,150000000000) == 1
@assert rank_map(short,2,150000000001) == 0
@assert A.check_coarsening(interval,short;max_regions=1).valid
@assert !describe(interval).materialized
```

The three labels describe the grades before, during and after the interval.
Inside each part the active submatrix is fixed. Keeping its original row
and column order preserves the maps at the boundaries. The number of parts
can exceed the minimum possible number of labels.

These reductions work on the records without constructing the original
diagram. Otherwise TamerOp uses a stored computational fringe when available
or constructs the full diagram on $P$, subject to `max_regions`. Use
`method=:uptight` to request the general fringe construction on a changing
chain, grid or planar quotient. Pass the same method to `A.encoding_requirements`.

### Reduce a product of chains

Consider a module that has dimension one exactly when $x \geq 1$ and
$y \geq 1$. Its nonzero spaces are connected by identity maps. Suppose
we received it on a grid with 400,000 intervals along $x$ and 500,000
along $y$. In file order, cell $(2,2)$ is vertex $500002$.

```julia
header = """
    fenc
    field Q
    parameters x y
    target cells
    classifier cuts
    axis x range 1 1 399999
    axis y range 1 1 499999
    """
plane = encode(read_fenc(IOBuffer(header * """
    diagram fringe
    region born = up(500002)
    region alive = true
    columns born
    rows alive
    matrix identity
    """)))
plan = A.encoding_requirements(plane)
@assert plan.target_vertices == 200_000_000_000
@assert plan.coarsening === :grid && plan.coarsened_axes == [2,2]
four = coarsen(plane)
@assert A.check_coarsening(plane,four;max_regions=1,max_cells=1).valid
@assert rank_map(four,(1,1),(3,4)) == 1
@assert rank_map(four,(0,1),(3,4)) == 0
```

The two cuts at 1 divide the plane into four rectangles. In any number of
parameters, a generator of an upset contributes a cut just before its
coordinate on each axis. A generator of a downset contributes one just
after it. Within a product of the resulting intervals every membership
test has a fixed answer. The image therefore has a fixed basis there.
Projecting its columns onto the surviving rows gives the maps between
blocks. This also explains why the dimensions alone would be insufficient.

For `target cells` the reduced file keeps the selected cuts, including
strict inequalities, exact algebraic values and axis directions. The new
product can itself remain implicit. A finite source with the identity
classifier instead needs a table in file order. Inspect `plan.table_runs`
for the number of runs when known. With an existing table, a range can
split into several runs. `coarsen(enc;max_cells=250_000)` limits that
expansion. If predicting the count would require composing the table,
`plan.coarsening_within_limit` returns `nothing` under a finite limit.
Use `max_cells=nothing` to permit an arbitrarily long table.

We can compare the original file to a quotient with one generator born
at cell $(2,2)$. The two files describe the same diagram on every cell.
Checking the four rectangles and the arrows between adjacent rectangles
suffices. With different classifiers, a pullback comparison can require a
joint partition of the reduced grids.

```julia
quotient = encode(read_fenc(IOBuffer(header * """
    diagram quotient
    generators 1
    2 2
    relations 0
    """)))
@assert A.check_encoding_equivalence(plane,quotient;mode=:encoding,max_regions=4).valid
@assert A.check_encoding_equivalence(four,quotient;mode=:pullback,max_regions=4).valid
@assert !describe(plane).materialized && !describe(quotient).materialized
```

### Keep coordinates through a transformation

Consider the arrow $\mathbb Q \xrightarrow{2} \mathbb Q$. We can represent
both grades by the same label. Its structure map to itself is the identity.
Where did the factor of two go? If $B_i$ takes the original coordinates at
grade $i$ into the new basis, then $B_2[2]=B_1$. A vector with coordinate 3
at grade 1 and its image with coordinate 6 at grade 2 must have the same
coordinate in the new space.

```julia
using TamerOp
import TamerOp.Advanced as A

original = encode(read_fenc(IOBuffer("""
    fenc finite
    field Q
    vertices 2
    relations chain
    target source
    classifier identity
    diagram matrices
    dimensions 1 1
    maps 1
    map 1 2
    matrix constant 2
    """)))
coarse = coarsen(original)
t = A.identification(coarse)
@assert A.check_coarsening(original,coarse).valid
@assert A.identification_matrix(t,2) * [2;;] == A.identification_matrix(t,1)
v = A.transport(t,1,[3])
@assert v == A.transport(t,2,[6])
@assert A.transport(inv(t),1,v) == [3]
saving = A.encoding_requirements(coarse).serialization
@assert saving.companion_for_steps
write_fenc("coarse.fenc",coarse)
A.write_identification("arrow.json",t)
```

The Fenc file contains the final encoding in its own bases. The optional
companion includes the original encoding, the intermediate steps and the
final encoding. In a new Julia session we can check the identification
without the original Julia objects or a path to the input file.

Read `A.encoding_requirements(enc).serialization` before choosing a file.
The report describes what a successful write preserves. The usual limits
on fields, classifiers and expansion still apply.

| Field | Meaning |
| --- | --- |
| `generator_coordinates` | The encoding can express vectors in the original presentation generators. |
| `fenc.generator_coordinates` | The standalone Fenc file retains those original generator coordinates. |
| `fenc.cell_transport` | The file recovers transport from grid cells to image labels. |
| `companion_for_coordinates` | The original generators require the companion after this transformation. |
| `companion_for_steps` | The encoding has explicit transformation steps. Save the companion to keep the entire path. |

A standalone contraction can reconstruct a step from its quotient even
when no steps were explicitly recorded. The companion makes that step
explicit on reopening. The `retains_steps` field for each saving method
reports whether the reopened result has a recorded step.

```julia
using TamerOp
import TamerOp.Advanced as A

t = A.read_identification("arrow.json")
a,b = A.identification_source(t),A.identification_target(t)
@assert A.check_identification(t).valid
@assert A.check_encoding_equivalence(a,b;mode=:pullback).valid
@assert A.transport(inv(t),2,A.transport(t,1,[3])) == [6]
```

For a module $M$ over the original grades, an identification gives maps
$T_x:M(x)\to N(\pi(x))$. They are invertible and satisfy
$T_y M(x\le y)=N(\pi(x)\le\pi(y)) T_x$. After coarsening by $g$ the
new map is $B_{\pi(x)}T_x$. Use `A.identification(result)` to recover all
retained steps, or `A.compose_identifications(f,g)` to apply $f$ followed
by $g$ when the intermediate encodings agree in their chosen bases.

Suppose two results retain maps $U_x$ and $V_x$ from the same input.
To carry a vector from the first result to the second, `A.identification`
uses $V_x U_x^{-1}$. For example, if the original vector has coordinates
$2$ and $3$ in the two results, transport sends $2$ to $3$ even when the
two diagrams have identical records.

The companion uses the fields supported by Fenc. A standalone encoding
starts in its own coordinates unless a quotient supplies the original cell
bases. To relate an independent module, supply its encoding and a witness.

### Save a native grid

```julia
cloud = PointCloud([[0.0], [1.0], [3.0]])
grid = encode(cloud, FiltrationSpec(kind=:rips, max_dim=1); degree=0)
write_fenc("grid.fenc", grid)
saved = read_fenc("grid.fenc")
@assert rank_map(saved, (0,), (1,)) == rank_map(grid, (0,), (1,))
```

The first stored coordinate gives an included endpoint of the source.
The sign of the coordinate determines which side of that endpoint belongs
to the source. For instance, with sign `-1`, coordinates `[-7, -5]` give
the source `x <= 7`. The second cell contains exactly the grades `x <= 5`.
Pass the original value of `x` to a query.

The order of the chain also matters. Reversing that chain makes the
source order ascending. The file then visits the cell `x <= 5` first and
uses the strict cut `x > 5` to enter the other cell. The grade 5 stays
in its original cell. The writer preserves the source order even when
coarsening sends both cells to one label.

Grid coordinates are real by default, even when the thresholds are
integers. Use `PipelineOptions(axis_kind=:zn)` for integer axes in
ingestion or `integer_axes=(false, true)` when constructing a
`GridEncodingMap` with one real and one integer coordinate.

### Work with a saved classifier

`encode(saved)` recovers a grid when each cell is a separate vertex, each
axis has an initial grade and extends indefinitely in its declared direction,
and every threshold belongs to the cell that starts there. The grid keeps
the original order on each coordinate. For example, a decreasing integer
coordinate still rejects fractional queries after loading.

```julia
restored = encode(saved)
@assert encoding_axes(restored) == encoding_axes(grid)
U = A.structure_map(restored, (0,), (1,))
V = A.structure_map(restored, (1,), (2,))
@assert U == [1 1 0; 0 0 1]
@assert V * U == A.structure_map(restored, (0,), (2,)) == [1 1 1]
@assert betti_table(restored; vertices=[1, 2]) == [3 0; 0 1]
@assert !describe(restored).materialized
@assert restricted_hilbert(restored) == restricted_hilbert(grid)
```

At radius 1 the first two points belong to one component. The first two
columns of `U` therefore agree. At radius 2 the third point joins them.
The rows of `U` and the columns of `V` use the same basis at radius 1,
so the product gives the map from radius 0 to radius 2.

The two Betti columns refer to the vertices at radii 0 and 1. The first
row counts generators and the second counts relations. Three components
appear at radius 0 and the first merger gives one relation at radius 1.

By default a rank query rejects grades outside the grid. With
`opts = A.InvariantOptions(strict=false)`, `rank_map(restored, x, y; opts)`
returns zero when either grade lies outside the window. This convention
also applies to products of intervals after composition and reopening.
Two grades inside the window must still be ordered. A point query with
`restricted_hilbert(M, pi, x; opts)` uses the same window convention.
Coordinates must be finite, and integer axes require integral coordinates
even with `strict=false`. Queries on the document itself always require
grades in its source.

`encoding_axes` gives coordinates in increasing index order. For a
descending axis these are the negatives of the original coordinates.
`encoding_representatives(restored)` gives a source grade
for every vertex in the original coordinates. On a grid you can index this
collection at one vertex without computing the other representatives.

For real cuts the axes give the thresholds. For a lattice they give one
integer in each slab, including the slab below the first threshold. A strict test
and an inclusive test at the same threshold can isolate a single point.
Use the classifier to determine membership. Several cells can have the
same label. A representative is one grade with that label. Polynomial
cases and classifiers with unused labels can return `nothing` for the
representatives.

### Sample a line

On the line `x(t) = x0 + t*d`, each component of `d` must follow the
order of its axis or be zero. At least one component must be nonzero.
For example, `d = [1, -1]` is valid when the first axis is ascending and
the second is descending. The source order still applies when the whole
line has one label. Give each direction and offset exactly one component
per source axis.

Supply finite sample times in nondecreasing order. For a uniform sample,
`nsteps` must be positive. With two or more samples on a real axis the
first and last times are the specified bounds after clipping.

Sampling records the space at each requested grade. For the strict cut
`x > 1/10` on the line `x(t) = t`, the samples `0, 1//10, 1//5, 3//10`
first enter the new cell at `1//5`. Use rational or algebraic values to
test exact boundaries. A floating point input already represents a
rounded number. A cached slice plan distinguishes exact parameter times
from floating point times even when their numeric values agree. For example,
`1 + 2.0^(-55)` rounds to `1.0`, while `1 + 1//(2^55)` is strictly greater
than one.

On an integer axis every sampled coordinate must be integral. For example,
`matching_distance` normalizes the direction `(1,2)` to `(1//3,2//3)` by
default. Starting at the origin on the integer plane, the line reaches
`(1,2)` at time `3`. Automatic sampling chooses multiples of three within
the window. Explicit times such as `ts=0:3:12` use the same units.

A fractional offset can shift the set of admissible integer times. With
offset `(1//2,1//2)` and direction `(1//2,1//2)`, both coordinates equal
$(1+t)/2$. Automatic sampling chooses odd integers. If the integer axes
impose incompatible conditions on the time, the sampler raises an error.

If all integer coordinates are constant along the line, the sampling times
can vary continuously. For example, the line $(0,t)$ on $\mathbb Z\times\mathbb R$
admits the three uniform samples $1/4,1/2,3/4$. For a lattice line,
`slice_barcodes` accepts `kmin=a, kmax_param=b` as shorthand for
`ts=a:b`. Choose one way to specify the times. The lattice bounds cannot
be combined with `ts`, `tmin` or `tmax`.

A bar that survives the last sample ends one sampling step later. The
step is the difference between the last two sample times, or one for a
single sample or a final step of zero. The example above therefore ends
at `2//5`. Removing consecutive repetitions of a label preserves this
endpoint. With explicit times, offsets and directions, a slice needs no
representative grades. To clip the line, supply a box in source coordinates.
An explicit `box=:auto` in `InvariantOptions` clips to `window_box(pi)`.
With no times or box, the slice compiler uses the source bounds on exact
grids. On a bounded Fenc axis it uses the first and last permitted grades
when they exist, even if coarsening removes every cut. On an open real
side it uses a representative of the outermost cell.
For each supplied time `t`, clipping checks the source coordinates
`offset + t * direction` against the closed box.

For a filtration that retains its events, a degree zero query with explicit
directions and offsets can compute continuous persistence. Omit sample
times, time bounds, step counts and the box to use those events. Specifying
a box requests sampling even when the box is `:auto`. A class that persists
forever on the continuous line ends at infinity. In a sampled barcode it
ends one step after the last retained time.

By default, `drop_unknown=true` skips samples outside the window, including
after coarsening and reopening. With `strict=false` and `drop_unknown=false`,
`slice_chain` records an unknown sample with label zero. A barcode cannot
use this label because there is no space or map assigned to it.

If the target labels are already known, use `slice_barcode(enc, chain)`.
The labels must form a nondecreasing chain. Repeated labels keep their
positions. For example, `slice_barcode(enc, [u, u, v]; values=[0, 2, 5, 9])`
uses the identity at `u`, then the map from `u` to `v`. A class present
throughout the chain gives the interval `[0, 9)`. Supply finite values
in nondecreasing order. If the final endpoint is omitted and one more
step would overflow a machine integer, the barcode uses `BigInt`. For
rational times the step is computed with arbitrary precision even when
the final endpoint fits in the original type. The same rules apply to
`values` on a sampled line, including when `packed=true`.

For `mp_landscape`, use `ts` for the sample times along a line and
`tgrid` for the times at which to evaluate the landscape. On a lattice,
`directions=[[1,1]]` advances both coordinates by one at each integer
step. The landscape can still be evaluated between those steps. Supply
at least two distinct finite evaluation times. Use the same evaluation
grid for both landscapes when computing a distance or inner product.

### Inspect a selection

For one space or map use `A.visual_spec(enc; kind=:module_inspector,
pair=(u, v))` or pass `vertex=u`. If the order exceeds the drawing or
expansion limit, the inspector shows only the selection. The option
`matrix_limit=(r,c)` displays at most `r` rows and `c` columns. An identity,
diagonal or constant matrix stored in compact form stays compact in the
inspection snapshot and its saved data. A sparse matrix retains all its
stored entries, including those outside the displayed block. Composing
two diagonal maps keeps diagonal storage even when the intermediate
space has smaller dimension.

For a planar classifier with region geometry,
`A.visual_spec(enc; kind=:rank_query_overlay, pair=(x, y))` computes the
requested rank directly. Drawing the regions can still require a visit to
every source cell.

For `kind=:generalized_rank` the selected labels must be connected and
order-convex. When the whole diagram exceeds the drawing or expansion
limit, the panel shows the order on those labels. A parameter atlas
can also draw just its sampled labels. An edge there can represent a
composite map through omitted labels. The numbers in the drawing refer
to the original target.

A saved view can embed a Fenc document or refer to a `.fenc` file.
For box and lattice classifiers in two dimensions, the inspector uses
the cuts to recover the regions, including those that consist of a
single edge or point. Drawing these regions visits the source cells.
The default limit is 10,000 cells for a classifier read from these cuts.

The view preserves the bases in which selected vectors were given.
When the exact encoding retains a finite Fringe presentation, the
embedded source stores it separately so that the same rows and columns
can be selected again. The reader checks the field, labelled order,
dimensions and ranks on covers. These checks alone cannot establish
an isomorphism. For example, two maps of rank one through a plane can
have a composite of rank zero or one. Coarsening and Hom computations
therefore use the saved diagram. The separate presentation supplies
the supports for inspection.

For numerical coefficients, the view stores the classifier separately from
the matrices. A standalone Fenc file requires rational coefficients or
a prime field.

The classifier tells you which grades give the same label. It cannot
tell you whether the author used every critical grade when choosing
thresholds. Keep the input and filtration separately if you need to
repeat that construction.

Writing `encoding_module(grid)` alone takes the finite target as the
source. To retain the assignment from the original grades, write `grid`.

## Start with a planar presentation

The [SCC2020 example](SCC2020.md#a-presentation-with-two-generators) has
two generators and two relations. We can keep their grades and sparse
coefficients and compute a quotient at each requested cell.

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
write_fenc("plane.fenc", S)
plane = read_fenc("plane.fenc")
@assert describe(plane).vertices == 6
@assert rank_map(plane, (1, 1), (2, 1)) == 1
@assert rank_map(plane, (1, 1), (3, 1)) == 0
@assert rank_map(plane, (-1, 0), (-1, 0)) == 0
```

The four distinct first coordinates and two distinct second coordinates
cut the plane into $5 \times 3$ cells. Each axis includes the interval below
its first threshold. `encode(S; classifier=:cuts)` uses all 15 cells.
`encode(S; classifier=:joins)` assigns each cell the coordinatewise maximum
of the birth cells of the generators and relations present there. The
empty maximum is the first cell on both axes. This gives six labels here.
A zero relation still contributes its grade to this classifier.

`write_fenc(path, S)` defaults to `:joins`. Pass `classifier=:cuts` to keep
all cells. Both choices require two parameters, ranks `r g` or `r g 0` and
all generator grades. The presentation degree is zero or one, respectively.
`write_fenc(path, encode(S))` keeps the window starting at the first
threshold of each axis. Grades below that window are outside its domain.
For a planar presentation in its presentation degree, this window uses
the same quotient bases before and after materialization. The writer
keeps the sparse quotient in either case.

### Supply contractions

A `collapse` file specifies which adjacent cells to identify. TamerOp
recovers the connected components of those steps. The label is the least
cell in lexicographic order in its component. A contracted map must be
invertible. Maps between labels use coordinates at their representatives,
including inverse maps when traversing a contracted step backwards.
The reader checks that the projected order has no cycle through distinct
labels and that paths give consistent maps. The same checks apply when
you supply rectangles directly.

```julia
import TamerOp.Advanced as A

S = read_scc(IOBuffer("""
scc2020
2
1 2
1 0 ; 1:-2 2
1 0 ;
0 0 ;
"""); field=TamerOp.CoreModules.QQField())
steps = [(:x, 2:3, 2:2), (:y, 1:1, 1:2)]
collapsed = encode(S; classifier=:collapse, contractions=steps)
write_fenc("collapsed.fenc", S; classifier=:collapse, contractions=steps)
transport = A.cell_transport(collapsed, (3,2))
@assert transport.representative == (2,2)
@assert transport.matrix == [1//2;;]
```

Both ranges give **cell indices**, starting at one. The first record
identifies horizontal neighbors inside the rectangle, the second vertical
neighbors. The first cell on each axis lies below its first threshold.
The relation identifies the second generator with twice the first. Moving
from cell $(3,2)$ to its representative reverses that map, so the
coordinate is multiplied by $1/2$. The structure map of the resulting
label to itself is the identity. `A.cell_transport` also accepts the
original document. Neither operation chooses contractions.

### Work in the original generators

In the contraction above, write $e_1,e_2$ for the generators in file order.
At grade $(1,0)$ the relation is $e_2=2e_1$. Thus $3e_1+4e_2$ represents
$11e_1$. The representative cell uses $e_2$ as its basis, so the encoded
coordinate is $11/2$.

```julia
x = (1,0)
@assert A.active_generators(collapsed,x) == [1,2]
@assert A.active_relations(collapsed,x) == [1]
w = A.coordinates(collapsed,x,[3,4])
@assert w == [11//2]
v = A.representative(collapsed,x,w)
@assert v == A.basis(collapsed,x)*w == [11,0]
@assert [3,4]-v == 4*[-2,1]
@assert A.coordinates(collapsed,x,v) == w
```

Each generator vector has one entry per original generator. A generator
absent at the requested grade must have coefficient zero. The columns of
`A.basis` lift the encoded basis vectors into the nonpivot generators
at that grade. Reducing a lift gives the original coordinates. Lifting
after reduction can change the input by a sum of active relations.

Use these queries with a planar quotient document, an encoding retaining
one or an identification starting at one. They apply to the default
window of a planar SCC2020 presentation and to `classifier=:cuts`, `:joins`
and `:collapse`. To retain the generator coordinates after a transformation
that writes only matrices to the final Fenc file, save the identification
as well. Its original quotient and the changes of basis recover the lifts.
A diagram of matrices alone does not specify the original generators.

### Work in the original Fringe columns

For a Fenc diagram written as `diagram fringe`, the generators are the
columns in file order. A column can be active even when its projection
onto the surviving rows is zero. At a grade $x$, let $F_x$ be the active
submatrix and let $B_x$ consist of its first independent columns in file
order. For a vector $v$ of original coefficients, `A.coordinates` returns
the unique $w$ satisfying $B_x w = F_x v_{\mathrm{active}}$ in this basis,
followed by any retained changes of basis.

Consider a presentation whose first row disappears after grade 2.
At grade 3 the active matrix is $[2\ \ 1]$. The image of $(3,4)$ is
$10$, and our basis vector is $2$, so the encoded coordinate is $5$.

```julia
columns = encode(read_fenc(IOBuffer("""
    fenc finite
    field Q
    vertices 4
    relations chain
    target source
    classifier identity
    diagram fringe
    region allgrades = true
    region early = down(2)
    columns allgrades allgrades
    rows early allgrades
    matrix dense
    1 0
    2 1
    """)))
short = coarsen(columns)
@assert A.active_generators(short,3) == [1,2]
@assert A.coordinates(short,2,[3,4]) == [3,4]
w = A.coordinates(short,3,[3,4])
@assert w == [5] == A.structure_map(short,2,3)*[3,4]
v = A.representative(short,3,w)
@assert v == A.basis(short,3)*w == [5,0]
@assert [2 1]*([3,4]-v) == [0]
```

The lift puts the coefficients on the selected columns. Other lifts differ
by an element of the kernel of $F_x$. A Fringe matrix defines this kernel
implicitly. Only a quotient lists relations for `A.active_relations`.

A reduction that keeps the ordered columns and their projections preserves
these queries in the standalone Fenc file. A reduction to `diagram constant`
discards the columns. In that case save the identification companion to
recover them. Check `A.encoding_requirements(short).serialization` before
choosing what to save.

## Compare encodings

For classifiers $a,b$ on the same domain, a pair $(i,j)$ is **realized**
if some grade $x$ satisfies $a(x)=i$ and $b(x)=j$. The following operations
retain precisely those pairs, numbered in lexicographic order.

```julia
cells = encode(S; classifier=:cuts)
joint = A.joint_encoding(cells, collapsed)
@assert A.check_joint_encoding(joint,cells,collapsed).valid
translated = common_refinement(cells, collapsed, joint)
p = projection_maps(joint)
x = (1,0)
i = A.locate(encoding_map(joint), x)
@assert A.locate(p.left, i) == A.locate(encoding_map(cells), x)
@assert A.locate(p.right, i) == A.locate(encoding_map(collapsed), x)
```

Use `common_refinement(cells, collapsed; realized=true)` to construct the
refinement directly. When you supply the joint encoding, the default checks
also verify $p_1 j=a$ and $p_2 j=b$ for the two input classifiers. The
single argument form `A.check_joint_encoding(joint)` checks only the
internal structure of the joint classifier and projections. Use
`A.translated_encodings(translated)` to obtain the two encodings with the
common classifier. Both support grade queries, `write_fenc` and
`A.identification`. Without `realized=true` or a supplied joint encoding,
the default uses a shared target or the Cartesian product. The order on realized pairs is induced from the
product. It can include comparisons that no pair of ordered grades witnesses.
An identification on the source alone gives no conclusion about Ext or Tor
computed on the two targets.

Finite sources must have matching grades and order. On products of intervals
the coordinates must have matching types, directions and bounds. Two cut
partitions use their combined thresholds. A strict and an inclusive test at
the same real threshold can make a singleton cell. For polynomial cases,
Z3 checks which intersections contain a point in the domain. A cut at an
irrational algebraic number can also be expressed by the sign of its
minimal polynomial inside an interval isolating that root.

`max_regions` defaults to 10,000 realized pairs. Constructing their induced
order takes a quadratic number of comparisons. `max_cells` defaults to
250,000 and limits explicit source lists, runs and candidate intersections.
A compact grid can exceed this count if whole blocks have one label.

### Work with a large quotient

A million intervals on the first axis and 200,000 on the second give
200 billion labels. In the following quotient the second generator enters
at the first cut on the first axis. The relation identifies the two
generators once the first cut on the second axis has also been crossed.

```julia
using TamerOp
import TamerOp.Advanced as A

cells = encode(read_fenc(IOBuffer("""
    fenc
    field Q
    parameters x y
    target cells
    classifier cuts
    axis x range 1 1 999999
    axis y range 1 1 199999
    diagram quotient
    generators 2
    1 1
    2 1
    relations 1
    2 2 2
    1 1
    2 -1
    """)))
@assert A.encoding_requirements(cells).target_vertices == 200_000_000_000
joined = coarsen(cells)
@assert A.encoding_requirements(joined).target_vertices == 3
@assert A.check_encoding_equivalence(cells,joined;mode=:pullback).valid
view = common_refinement(cells,joined;realized=true,lazy=true)
u,v = A.locate(encoding_map(view),(1,0)), A.locate(encoding_map(view),(1,1))
for diagram in translated_modules(view)
    @assert A.structure_map(diagram;source=u,target=v) == [1 1]
end
A.write_identification("plane.json",joined)
t = A.read_identification("plane.json")
@assert A.transport(t,(1,0),[2,3]) == [2,3]
@assert !describe(A.identification_source(t)).materialized
```

Each cell and its join have the same active generators and relations.
Matching their entry conditions and sparse columns therefore identifies all
structure maps. This argument still applies when unused thresholds differ.
`A.encoding_requirements(cells,joined)` reports the comparison route and
upper bounds for an explicit joint image. The lazy view returns the pair
of labels at a grade. It checks that each pair supplied to a projected
diagram occurs. When all pairs already come from `A.locate(encoding_map(view),x)`,
`translated_modules(view;check=false)` skips the search for a witness.

`A.reclassify(joined;classifier=:cuts)` recovers the original grid. The
same operation accepts `:joins` and `:collapse` with supplied contraction
rectangles. Cell indices continue to refer to the original axes. For
contractions, transport uses the validated path to the representative.
General contractions can require an explicit subdivision and respect
`max_cells`.

### Which grades have a given label?

The fiber of $i$ consists of the grades $x$ with $\pi(x)=i$. In the
large example, a single grid cell determines a join. A different join
paired with that cell is impossible even if both labels occur separately.

```julia
i,j = A.locate(encoding_map(view),(1,0))
f = A.encoding_fiber(cells,i)
g = A.encoding_fiber(joined,j)
@assert (1,0) in intersect(f,g)
@assert A.is_realized(view,(i,j))
@assert !A.is_realized(view,(i,1))
@assert isempty(A.encoding_fiber(view,(i,1)))
x = A.encoding_representative(view,(i,j))
@assert x in f && x in g
```

Use numerical vertices on encodings and file labels on documents.
`describe(f)` gives the ranges of positions in a finite table or the
ranges of cell numbers in a cut grid, when available. These ranges can be
disconnected. For polynomial cases the description gives the formulas
whose union defines the fiber inside the domain. Other classifiers can
keep the membership test as a predicate. An intersection retains the
two conditions on the same grades.

A witness for a polynomial fiber can have irrational coordinates. For
example, the grade with $t^2=2$ in $[0,\sqrt{2}]$ must be $\sqrt{2}$.
The solver returns an exact root and TamerOp checks the classifier at the
resulting grade. If a decision exceeds `max_cells`, the query raises
`A.UnsupportedFenc`. Only a proved empty fiber gives `nothing`.

### Verify a proposed identification

`A.check_encoding_equivalence(left, right; mode, witness)` accepts Fenc
documents or encodings. Read `.valid` and `.issues` on the result.

| Mode | What is checked |
| --- | --- |
| `:stored` | Original Fenc records, including names, assignments, contractions and the chosen diagram. Formatting differences such as comments and line endings are ignored. |
| `:encoding` (default) | A bijection of the two targets preserving and reflecting order, matching the classifiers and identifying all spaces and maps, including unused vertices. |
| `:pullback` | Changes of basis on the source commuting with its structure maps. By default an explicit list gives one matrix per realized pair in lexicographic order. |

In `:encoding` mode, use `witness=(labels=g, bases=B)`. Vertex $i$
corresponds to $g(i)$ and $B_i$ carries coordinates from the left space
into the right one. Each matrix must be invertible over the common field.
Basis matrices and vectors passed to `A.transport` require finite entries.
Over the rationals, a floating point entry denotes its exact binary value.
Use `1//10` for one tenth since `0.1` denotes a nearby rational.
For every generating arrow $i\le j$, the check is
$B_j L_{ij}=R_{g(i),g(j)}B_i$. For example, maps given by the scalars
2 and 3 on a chain of two vertices commute with the changes of basis
`B = [[2;;], [3;;]]` over the rationals. Equal dimensions and ranks alone
do not check that equation.

For `RealField` the checker verifies the equations and compares ranks
using the exact binary values stored in the matrices. A proposed basis
must also be invertible at the field tolerance so that `A.transport` can
solve the reverse change of coordinates. A difference in numerical rank
alone cannot rule out an isomorphism.

With no supplied witness, pullback checks and `A.identification` first
look for a retained identification. For two independently opened quotients
of the same presentation they can recover the transport through the cells,
including the factor of $1/2$ above. Otherwise they try identity coordinates.
Coarsening also requires a monotone assignment. For example, a grid
determines its contraction on the same cells. When a direct postcomposition
supplies the assignment, the companion saves it alongside the bases.
Supplying a witness always selects that witness. Stored comparisons take no witness.

For two encodings, `A.encoding_requirements(left,right;mode,witness).route`
predicts the `.route` of the comparison with those same options. Supply
`mode=:coarsening` for `A.check_coarsening`. Inspection defaults to
`:pullback`, while `A.check_encoding_equivalence` defaults to `:encoding`.
The `:stored` route compares records even when the source domains differ.
It needs no common refinement, so the refinement bounds are `nothing`
and `lazy_joint` is false.

| Route | Computation |
| --- | --- |
| `:retained` | Recheck a path of previously recorded identifications. |
| `:quotient` | Recover transport from the shared presentation. |
| `:constant` | Compare constant dimensions on the common source or target. |
| `:chain` | Check the intervals of a Fringe diagram and their boundary maps. A pullback may still require a joint partition of the reduced classifiers. |
| `:grid` | Check products of intervals where the active presentation is fixed, including maps between neighboring blocks. |
| `:stored`, `:records` | Compare stored records or use their equality to establish the identity. |
| `:direct` | Check a postcomposition using its original label assignment. |
| `:partition` | Form the realized pairs and check the corresponding equations. |

A route predicts the computation. It does not certify the witness or
guarantee that the available budget suffices. Read `.method` for the
choice of witness and `.status` for the conclusion.

| Status | Conclusion |
| --- | --- |
| `:verified` | The comparison holds in the requested mode. |
| `:rejected` | The candidate or the comparison input failed a check. This leaves other candidates open. |
| `:obstruction` | The requested comparison is impossible. For example, different dimensions at a common grade rule out every pullback identification. |
| `:inconclusive` | The operation is unsupported or exceeded its budget. Use `on_limit=:report` for this result. The default raises `A.UnsupportedFenc`. |

For example, two nonzero scalar arrows over the rationals can be
identified by changing coordinates. A failure with identity matrices
rejects just those matrices. A zero arrow and a nonzero arrow have
different ranks in every basis.

A single matrix per realized pair can be too restrictive. Let the source
consist of two disjoint arrows $1\to 2$ and $3\to 4$, with labels
$(a,b,a,c)$. In the first diagram both arrows project onto the first
coordinate. In the second diagram the arrow to $c$ projects onto the
second coordinate. Exchanging coordinates at grade 3 alone identifies
the two pullbacks. A single matrix at label $a$ cannot do this because
its two rows would have to be proportional.

For this example use `witness=(grades=([1 0;0 1],[1;;],[0 1;1 0],[1;;]),)`.
The matrices follow the order of the grades in the first finite source.
More generally, `witness=(refinement=R,bases=W)` supplies one matrix per
attained vertex of an auxiliary classifier, in increasing numerical order.
Each such vertex must determine one label on each side. Only comparisons
witnessed by ordered grades impose equations. Use
`A.identification(left,right;witness)` to retain a verified choice.

`A.check_coarsening(original, coarse; witness=(labels=g, bases=B))`
checks the same equations with a monotone assignment that may identify
vertices. A direct postcomposition remembers its assignment. Equal
records admit the identity assignment. A rejected witness leaves other
identifications open. Use the same `on_limit` option as for equivalence.

## Validation and size limits

`read_fenc` checks the file by default. This includes order preservation,
coverage and disjointness of polynomial cases, agreement of matrix products
along different paths and validity of quotient relations. For a generated
order it projects comparisons through the classifier. Polynomial cases
require real coordinates. The checks use only grades in the declared
intervals and respect the direction of each coordinate. An explicitly
declared order can have additional comparisons and unused vertices.

`validation=:syntax` skips global checks. The resulting document supports
inspection. `A.check_fenc(doc)` checks the saved records and reports `valid`
and `issues`. It leaves the document unchanged. Read with the default
validation to query it. `ArgumentError` reports invalid input.
`A.UnsupportedFenc` reports an unsupported selector, operation or resource
requirement. Reaching a limit does not establish that the file is invalid.

- `A.locate`, `A.dim_at`, `A.structure_map` and `rank_map` can query an
  implicit target without listing its labels. Use `rank_map` if only the
  rank is needed. On a quotient it eliminates relations at the destination,
  starting with generators absent at the source. Computing the matrix can
  also require finding a path and composing the maps along it.
- `restriction` along a finite map builds the diagram on the supplied
  source. For a realized joint image, `common_refinement(A, B, joint)`
  restricts both diagrams along their projections. Each new cover carries
  the original map between its endpoints, including composites and
  identities at repeated labels. When the same implicit target is read
  twice, the order can be recognized from the data defining its labels
  and comparisons. If comparison requires visiting the whole order,
  the expansion limit applies. Reusing `encoding_poset(enc)` as the
  target of the map avoids this comparison.
- `generalized_rank` uses the selected spaces and maps. It checks
  that the selection is connected and contains each interval
  between its vertices. A product of chains gives the size of an interval
  from its side lengths. Other orders can require checks against all
  ambient vertices, subject to the order budget.
  `interval_rank_summary` runs these checks on each region in the
  supplied family. The signed coefficients refer to that family.
- `jordan_type(enc; slices, witness=true)` retains the block matrices
  between consecutive disjoint subsets in the original stalk bases.
  `multirank` computes the rank of one such block. A single source and
  target require just one rank query if they are ordered.
- Sampled barcodes use ranks between the sampled labels. The complete
  `rank_invariant` visits every comparable pair and respects the expansion
  limit even when no module is built. Its output can have quadratic size.
- A callback `f(enc::EncodingResult)` passed to `invariant` can ask for
  just one map or rank. A callback taking a module can require full expansion.
- The Euler signed measure can use dimensions alone. Computing the whole
  dimension vector still visits the target vertices. For a box or a Fenc
  classifier with cuts, `encoding_axes` records the walls. Two cuts at the
  same threshold delimit a singleton. The default Euler grid samples each
  cell once, including that singleton. For a descending
  parameter `k` the grid records `-k`, so its indices increase in the
  source order. If an integer difference overflows, the measure uses
  `BigInt` weights.
- On a product of chains, `betti_table(enc; vertices=...)` can compute each
  column using its vertex and those reached by moving one step back in any
  subset of coordinates. Implicit diagrams use this formula even with
  an explicit `SessionCache`. Separated selections are processed in batches.
  Other orders and individual cubes beyond the local size limit can
  require the full module.
- For contractions the reader first checks whether intervals of contracted
  steps permit a sweep by columns. The sweep allows up to 20 million axis
  positions in total and 20 million intervals in each direction before
  merging overlaps. A second attempt can complete contracted sides
  forced by commuting squares. When the interval conditions still fail, the
  general algorithm visits individual cells. `read_fenc(io; max_cells=250_000)`
  limits this last calculation. Set `max_cells=nothing` to remove that limit.
- `A.check_poset(encoding_poset(enc))` checks a product by its axes and
  strides. For an implicit image it uses the order verified during reading
  and checks the number of labels against the index of representatives.
  Neither check lists all pairs of labels.
- `encode(doc; max_regions=10_000)` limits expansion. The limit applies to
  the full order matrix and the cover graph, including those of a recovered
  grid. `dimensions(enc)` visits
  the labels. `encoding_module(enc)` also builds the cover maps and caches
  the module. `output=:raw` constructs a finite Fringe presentation.
  Use `encode(doc; max_regions=nothing)` to remove the label limit.
  By default expansion also stops at 20 million entries across the dense
  cover matrices. Removing the label limit removes this guard as well.
- When an implicit native grid has the cell order, the writer uses a
  sparse quotient when available. Otherwise it queries dimensions and
  cover maps individually. Explicit grid export still visits all cells
  and buffers the file for validation. Use `write_fenc(io, enc; max_cells=...)`
  to change the default limit of 250,000 cells for that traversal.
- Strict validation of explicit matrices with nonzero spaces handles up to
  five million vertices.
- For native boxes and lattices, the writer traverses an existing table
  in file order. For a lattice stored by signatures it can skip a whole
  block when the two opposite corners have the same label. Monotonicity
  forces every cell between them to have that label. The file can still
  grow in proportion to the number of cells if labels change frequently.
- A product with a range of more than 250,000 cells on one axis keeps
  that axis implicit. Point queries use the range directly. Requesting
  all its thresholds or all representatives is subject to `max_regions`.
