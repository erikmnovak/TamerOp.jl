# From a Fringe presentation to a persistence module

Use `doc = read_fringe("module.fringe")` to read the presentation and
`enc = encode(doc)` to compute its module. A grade is a tuple of real
coordinates in the order listed after `parameters`. At each grade the file
selects rows and columns of a matrix. The span of the selected columns,
restricted to the selected rows, is the vector space at that grade.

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

## Reading, checking and writing files

| Task | Julia call |
| --- | --- |
| Inspect the field, parameters and language | `TamerOp.DataFileIO.detail(inspect_data_file(path))` |
| Read a file by its suffix | `load_data("module.fringe")` |
| Read a file with another suffix | `read_fringe(path)` or `load_data(path; format=:fringe)` |
| Inspect the dimensions and number of nonzeros | `describe(doc)` |
| Check an edited document | `TamerOp.Advanced.check_fringe(doc)` |
| Write a document or a rational `PLFringe` | `write_fringe(path, doc)` |
| Write every coefficient in row order | `write_fringe(path, doc; storage=:dense)` |

The writer defaults to sparse storage. It preserves the field, formulas,
assignments and matrix entries of a document. It omits comments and normalizes
spacing and scalars. A matrix with rows and no columns requires sparse storage.

By default, `read_fringe` and `write_fringe` verify the three geometric
conditions in the [Fringe specification](https://github.com/erikmnovak/fringe-format/blob/main/spec/fringe.md#4-validity-conditions).
A column stays present as grades increase. A row stays absent once it
disappears. Each nonzero entry has a grade where its row and column are both
present. TamerOp uses Z3 to decide these conditions over the reals.

`encode` checks the document and finds each combination of active rows and
columns that occurs at a real grade. The number of combinations can grow
exponentially. The default limit is 10,000. Change it with
`encode(doc; max_regions=20_000)` or remove it with `max_regions=nothing`.

Use `validation=:syntax` with the reader or writer to check the records,
names, formulas and matrix without checking geometry. This also lets you
inspect and write RestrictedAnalytic files. TamerOp cannot verify their
geometry or encode them. Invalid files raise `ArgumentError`. An unknown
language, an unavailable geometric check or an exceeded encoding limit
raises `TamerOp.Advanced.UnsupportedFringe`.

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
