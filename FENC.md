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

```julia
enc = encode(doc)
@assert !describe(enc).materialized
@assert rank_map(enc, (0,), (2,)) == 0
@assert A.locate(encoding_map(enc), (0,)) == 2
@assert dimensions(enc) == [0, 1, 0]
M = encoding_module(enc)
```

On the document, labels are names, integers starting at 1 or pairs of
cell indices. On an `EncodingResult`, the usual vertex interface uses
integers starting at 1. Named vertices follow declaration order. Pairs
follow lexicographic order. A grid advances the last coordinate first.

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
| A Fenc document or its encoding | The original records, including names, intermediate assignments, choices of bases and contracted steps. |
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

The supported fields are the rationals and prime fields. The writer needs
a classifier defined on the whole source. If an encoding covers only a
window, writing `encoding_module(enc)` alone takes its finite target as
the source. This loses the assignment from the original grades.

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
The existing `encode(S)` uses the grid starting at the first threshold of
each axis. Grades below that window are outside its domain.

### Read an existing contraction

A `collapse` file specifies which adjacent cells to identify. TamerOp
recovers the connected components of those steps. The label is the least
cell in lexicographic order in its component. A contracted map must be
invertible. Maps between labels use coordinates at their representatives,
including inverse maps when traversing a contracted step backwards.
The reader checks that the projected order has no cycle through distinct
labels and that paths give consistent maps. It takes the contractions
from the file. It does not choose contractions or certify minimality.

## Validation and size limits

`read_fenc` checks the file by default. This includes order preservation,
coverage and disjointness of polynomial cases, agreement of matrix products
along different paths and validity of quotient relations. For a generated
order it projects comparisons through the classifier. An explicitly
declared order can have additional comparisons and unused vertices.

`validation=:syntax` skips global checks. The resulting document supports
inspection. `A.check_fenc(doc)` checks the saved records and reports `valid`
and `issues`. It leaves the document unchanged. Read with the default
validation to query it. `ArgumentError` reports invalid input.
`A.UnsupportedFenc` reports an unsupported selector, operation or resource
requirement. Reaching a limit does not establish that the file is invalid.

- `rank_map` and `A.locate` work without listing the labels of an implicit
  target. A quotient rank query eliminates relations at the destination,
  starting with generators absent at the source. It does not construct the
  whole family of vector spaces.
- For contractions the reader first checks whether intervals of contracted
  steps permit a sweep by columns. The sweep allows up to 20 million axis
  positions in total and 20 million intervals in each direction before
  merging overlaps. When the interval conditions fail, the
  general algorithm visits individual cells. `read_fenc(io; max_cells=250_000)`
  limits this last calculation. Set `max_cells=nothing` to remove that limit.
- `encode(doc; max_regions=10_000)` limits expansion. `dimensions(enc)` visits
  the labels. `encoding_module(enc)` also builds the cover maps and caches
  the module. `output=:raw` constructs a finite Fringe presentation.
  Set `max_regions=nothing` on the document to remove the label limit.
  By default expansion also stops at 20 million entries across the dense
  cover matrices. Removing the label limit removes this guard as well.
- Strict validation of explicit matrices with nonzero spaces handles up to
  five million vertices. Exporting an explicit table of cuts from native
  boxes or lattice data handles up to ten million cells. The compact
  quotient records do not require such a table.
