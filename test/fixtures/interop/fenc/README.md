# Fenc conformance data

The [Fenc conformance guide](https://github.com/erikmnovak/fenc-format/blob/b39b9641862fef647b0163eb95ae175c18b86f8a/conformance/README.md)
specifies the queries and expected rejections. The tests use a local snapshot.

`examples.json` and `conformance.json` map paths relative to the two
directories to the complete text of the corresponding Fenc files. To
refresh them, sort the paths, use forward slashes as separators and keep
the original line breaks. Copy the answer keys and `rejections.json` from
the same revision and update the link above.

```sh
julia --project=. test/runtests.jl --file=test_data_pipeline.jl --file=test_contracts.jl --prefix=Fenc
```
