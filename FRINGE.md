# From a Fringe presentation to a persistence module

`read_fringe(path)` reads a presentation. Use `rank_map(doc, p, q)`
to compute one map rank or `encode(doc)` to construct a finite encoding.
Set `q = p` to compute the dimension at `p`. To
[save a presentation](#writing-a-computed-presentation), use `write_fringe(path, H)`.

| Header | Grade | Region language |
| --- | --- | --- |
| `fringe` | [Tuple of real coordinates](#two-generators-merge) | PolynomialQQ or RestrictedAnalytic |
| `fringe lattice` | [Tuple of integers](#integer-grades) | Flange |
| `fringe finite` | [Vertex name or index](#finite-grades) | Finite |

RestrictedAnalytic supports [reading and writing with syntax checks](#reading-checking-and-writing-files).
The [Fringe manual](https://github.com/erikmnovak/fringe-format/blob/main/FORMAT.md)
specifies the records, the region languages and the matrix conventions.

## Two generators merge

The following presentation describes the same module as the
[two generators in the SCC2020 guide](SCC2020.md#a-presentation-with-two-generators).
The SCC2020 file gives generators and relations. The Fringe file gives the
matrix whose image we take. The two matrices play different roles.

`x` and `y` are parameter names. `A`, `B`, `separate` and `alive` are names
for regions. You can rename any of them by changing its declaration and
every reference to it. The words `matrix dense` tell the reader to expect
all entries, one row per line.

```julia
using TamerOp

doc = read_fringe(IOBuffer("""
fringe
field Fp 2
parameters x y

region A = x >= 0 and y >= 1
region B = x >= 1 and y >= 0
region separate = not (x >= 2 and y >= 1)
region alive = not (x >= 3 and y >= 1)

columns A B
rows separate alive

matrix dense
1 0
1 1
"""))

enc = encode(doc)
@assert rank_map(enc, (1, 1), (1, 1)) == 2
@assert rank_map(enc, (1, 1), (2, 1)) == 1
@assert rank_map(enc, (1, 1), (3, 1)) == 0
```

Read the four sections in order.

1. The preamble fixes the coefficient field and the coordinates. Here the
   entries are taken modulo two. The coordinates still range over the reals.
2. Each `region` line names the set of grades satisfying its formula.
3. `columns A B` assigns the first column to `A` and the second to `B`.
   `rows separate alive` assigns the two rows in the same way.
4. The matrix gives the two column vectors `(1, 1)` and `(0, 1)`.

At `(1, 1)` both rows and columns are present, so the vectors are independent.
At `(2, 1)` the first row disappears. Both vectors project to `(1,)` and span
one dimension. At `(3, 1)` the second row disappears too.

For grades `p ≤ q` in every coordinate, `rank_map(enc, p, q)` measures the
dimension of the image of the map from the space at `p` to the space at `q`.
Keep the columns present at `p` and the rows present at `q` to compute that
rank directly from the matrix. Setting `q = p` gives the dimension at `p`.

## Curved boundaries

The default region language, PolynomialQQ, allows Boolean combinations of
polynomial comparisons with rational coefficients. The two regions below
meet only at the positive square root of two.

```julia
using TamerOp

doc = read_fringe(IOBuffer("""
fringe
field Q
parameters t

region right = t >= 0 and t^2 >= 2
region left = t <= 0 or t^2 <= 2

columns right
rows left

matrix sparse 1
1 1 7/3
"""))

enc = encode(doc)
a = sqrt(AlgebraicReal(2))
@assert rank_map(enc, (a,), (a,)) == 1
@assert rank_map(enc, (7//5,), (3//2,)) == 0
```

`matrix sparse 1` declares one nonzero entry. Its triple gives row 1,
column 1 and coefficient `7/3`. To query the boundary exactly, use
`AlgebraicReal`. A floating point coordinate represents its stored binary
value, so `sqrt(2.0)` misses this single point.

## Integer grades

In this strip the first coordinate ranges from 0 through 2. The star
leaves the second coordinate free. Both bounds are inclusive.

```julia
using TamerOp

strip = read_fringe(IOBuffer("""
fringe lattice
field Q
parameters x y

region F = flat(0, *)
region E = injective(2, *)

columns F
rows E

matrix dense
1
"""))

@assert rank_map(strip, (0,-1000), (2,1000)) == 1
@assert rank_map(strip, (2,1), (3,1)) == 0
enc = encode(strip)
@assert rank_map(enc, (0,0), (2,1)) == 1
```

The first call keeps the only column at `(0,-1000)` and the only row at
`(2,1000)`. The next call loses the row at `(3,1)`. The reader checks
that every nonzero coefficient has a common grade in its two regions
before `encode` constructs a flange.

## Finite grades

A finite file lists the vertices and gives pairs that generate the order.
With named vertices, pass their names to `rank_map`.

```julia
using TamerOp

doc = read_fringe(IOBuffer("""
fringe finite
field Fp 5
vertices (a b c)
relations 2
  a c
  b c

region U = up(a, b)
region D = down(c)

columns U
rows D

matrix identity
"""))

@assert rank_map(doc, "a", "c") == 1
@assert rank_map(encode(doc), "b", "c") == 1
```

The region `U` contains all three vertices. The two paths to `c` still
give just one column there. The vertices `a` and `b` are incomparable,
so there is no structure map from one to the other.

With `vertices 6` the grades are the integers 1 through 6. The order
still comes from `relations`. For example, `relations grid 2 3` numbers
the first row 1, 2, 3 and the second row 4, 5, 6. Vertex 2 lies below
3 and 5. It is incomparable with 4.

## A chain of 20,000 vertices

```julia
using TamerOp
import TamerOp.Advanced as A

chain = read_fringe(IOBuffer("""
fringe finite
field Q
vertices 20000
relations chain

region U[i in vertices] = up(i)
region D[i in vertices] = down(i)

columns U[*]
rows D[*]

matrix identity
"""))

@assert rank_map(chain, 3, 3) == 1
@assert rank_map(chain, 3, 4) == 0
enc = encode(chain)
@assert A.dim_at(enc, 3) == A.dim_at(enc, 4) == 1
@assert A.structure_map(enc, 3, 4) == [0;;]
@assert !describe(enc).materialized
@assert all(==(1), dimensions(enc))
```

At 3, columns 1 through 3 and rows 3 through 20,000 remain. The only
diagonal entry they share is entry 3. On the way to 4 we also lose row
3, leaving no shared diagonal entry.

If we replace both families with `region everywhere = true` and write
`columns everywhere*20000` and `rows everywhere*20000`, every diagonal
entry survives every comparison. All these maps have rank 20,000.

For a chain with an identity or diagonal matrix, `encode` stores one
interval per nonzero entry. For a nonzero constant matrix with at least
one column and row, every column is the same. The module has one interval
from the first column birth through the last grade with a row.
`A.dim_at(enc, p)` counts the intervals containing `p`. The sparse matrix
`A.structure_map(enc, p, q)` has a one for each interval containing both
endpoints. At each vertex the basis follows the order of the contributing
entries, including repeated intervals. `rank_map(enc, p, q)` counts the
continuing intervals directly.

Request `encoding_module(enc)` to construct the matrices for consecutive
vertices. On other finite orders, `encode`
constructs the module over the declared poset. For a single query on a
large poset, `rank_map(doc, p, q)` avoids constructing the module and
the full order matrix. A full encoding on an arbitrary finite poset can
require quadratic storage for its order. The native flange constructor
stores the coefficient matrix densely.

## Writing a computed presentation

Suppose two points at distance one enter at grade 0. The edge between
them enters at grade 1, so the two connected components merge. We can
save the resulting presentation on the two vertices of a finite chain or
on the integer lattice.

```julia
using TamerOp

data = PointCloud([[0.0], [1.0]])
spec = FiltrationSpec(kind=:rips, max_dim=1, axes=([0, 1],), axis_kind=:zn)
H = encode(data, spec; degree=0, stage=:fringe)
F = encode(data, spec; degree=0, stage=:flange)

write_fringe("chain.fringe", H)
write_fringe("lattice.fringe", F)

chain = read_fringe("chain.fringe")
lattice = read_fringe("lattice.fringe")
@assert rank_map(chain, 1, 1) == rank_map(lattice, (0,), (0,)) == 2
@assert rank_map(chain, 1, 2) == rank_map(lattice, (0,), (1,)) == 1
```

The distinction matters when we ask for a map. A `FringeModule` has
vertices numbered from 1. Here vertices 1 and 2 correspond to grades
0 and 1. A `Flange` uses the integer grades themselves. In a flat or
injective, `*` leaves the corresponding coordinate unrestricted.

To save the correspondence between the original grades and the finite
vertices, use [`write_fenc(path, enc)`](FENC.md#write-an-encoding) on a
supported encoding. To extract a presentation of the finite module, use
`H = TamerOp.Advanced.fringe_presentation(encode(read_fenc(path)))` and
then `write_fringe("module.fringe", H)`. This builds the finite module.

A presentation can use rational coefficients or a prime field. The
writer rejects numerical `RealField` coefficients. The real coordinates
of a `PLFringe` describe grades, independently of its rational coefficients.

## Reading, checking and writing files

| Task | Julia call |
| --- | --- |
| Inspect the field, grades and language | `TamerOp.DataFileIO.detail(inspect_data_file(path))` |
| Read a file by its suffix | `load_data("module.fringe")` |
| Read a file with another suffix | `read_fringe(path)` or `load_data(path; format=:fringe)` |
| Inspect the dimensions and number of nonzeros | `describe(doc)` |
| Inspect the projected columns | `TamerOp.Advanced.fringe_coefficients(doc; source=p, target=q)` |
| Check an edited document | `TamerOp.Advanced.check_fringe(doc)` |
| Write a document | `write_fringe(path, doc)` |
| Write a `FringeModule`, `Flange` or rational `PLFringe` | `write_fringe(path, H)` |
| Write every coefficient in row order | `write_fringe(path, doc; storage=:dense)` |

For finite presentations, the writer keeps the vertex indices. It uses
`relations chain` or `relations grid` when the numbering agrees, and
otherwise lists generators of the order. It can group principal regions
into indexed families. Repeated assignments can share a definition and
use a multiplicity, as in `columns U1*20000`.

For a `FringeModule` or `Flange`, the writer recognizes identity, diagonal
and constant matrices. A long diagonal with few nonzeros can be shorter
as sparse triples. For other matrices the writer uses sparse triples when
three times the number of nonzeros is at most the number of entries, and
dense rows otherwise. A `PLFringe` uses sparse triples by default.
Set `storage` to `:dense`, `:sparse`, `:identity`, `:diagonal` or `:constant`
to choose a form. The chosen form must represent every entry exactly.
A dense row needs at least one column.

Writing a `FringeDocument` preserves the field, grade labels and order,
unused region definitions, assignments and matrix entries. It keeps
identity, diagonal and constant forms and writes other matrices as sparse
triples by default. Spacing and scalar notation may change. Comments are
omitted.

By default, `read_fringe` and `write_fringe` verify the three geometric
conditions in the [Fringe specification](https://github.com/erikmnovak/fringe-format/blob/main/spec/fringe.md#4-validity-conditions).
A column stays present as grades increase. A row stays absent once it
disappears. Each nonzero entry has a grade where its row and column are both
present. For PolynomialQQ, TamerOp uses Z3 to check these conditions over the reals.

For PolynomialQQ, `encode` finds each combination of active rows and
columns that occurs at a real grade. The number of combinations can grow
exponentially. The default limit is 10,000. Change it with
`encode(doc; max_regions=20_000)` or remove it with `max_regions=nothing`.
For integer grades, `max_regions=nothing` selects the lattice backend's
default of 200,000 patterns. Supply a positive integer to change it.
A finite order has no default vertex limit. Here `max_regions` bounds
the number of declared vertices. These limits apply only to `encode`.

Use `validation=:syntax` with the reader or writer to check the records,
names, formulas and matrix without checking geometry. This also lets you
inspect and write RestrictedAnalytic files. TamerOp cannot verify their
geometry or encode them. Invalid files raise `ArgumentError`. An unknown
language or an unavailable geometric check raises
`TamerOp.Advanced.UnsupportedFringe`. Lattice bounds are arbitrary integers
for reading and direct queries. The native lattice encoding needs room
for the bounds and their adjacent integer grades in Julia's `Int` type.

## Existing PL fringe files

If you construct a `PLFringe` in Julia, pass that object to `write_fringe`
directly. If you have only a PL fringe JSON file from TamerOp 0.2.2, use
two Julia sessions with the same Julia version and working directory.

In the old environment, load the file and save a temporary local copy.

```julia
using TamerOp
import Serialization

f = TamerOp.Advanced.load_pl_fringe_json("old.json")
Serialization.serialize("local-copy.jls", f)
```

In the new environment, read only the copy you created yourself. Julia's
binary deserializer assumes trusted input.

```julia
using TamerOp
import Serialization

f = Serialization.deserialize("local-copy.jls")
write_fringe("module.fringe", f)
doc = read_fringe("module.fringe")
@assert doc.matrix == f.Phi
```

The writer restores each strict inequality from its stored bound and
offset. It checks the column and row regions and every nonzero overlap
before opening the destination file.
