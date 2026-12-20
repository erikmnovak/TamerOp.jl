# Fenc conformance data

The [Fenc conformance guide](https://github.com/erikmnovak/fenc-format/blob/1ac51524169bff72ef0d6e1df507b1d94e703a92/conformance/README.md)
specifies the queries and expected rejections. The tests use a local snapshot.

`examples.json` and `conformance.json` map paths relative to the two
directories to the complete text of the corresponding Fenc files. To
refresh them, sort the paths, use forward slashes as separators and keep
the original line breaks. Copy the answer keys and `rejections.json` from
the same revision and update the link above.

```sh
julia --project=. test/runtests.jl --file=test_data_pipeline.jl --file=test_contracts.jl --prefix=Fenc
```
