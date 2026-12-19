# Fringe conformance data

The [Fringe conformance guide](https://github.com/erikmnovak/fringe-format/blob/e99499985f6115502cda6dbc9cbaddfaa0c8c617/conformance/README.md)
defines the checks for this snapshot. See [LICENSE](LICENSE) for the terms.

The two dictionaries `examples.json` and `conformance.json` map relative
paths under the corresponding directories to the complete contents of the
`.fringe` files, including comments and line breaks. The other JSON files
are copies of `conformance/rejections.json` and `conformance/answer-keys/*.json`.
The tests run without a network connection or a separate checkout.

To refresh the snapshot, read every `.fringe` file in each directory as UTF-8,
sort by relative path, use forward slashes in the keys, and serialize each
dictionary as JSON. Copy the answers and license from the same revision.
Update the revision link and check the counts in the test.

Run the checks from the library root.

```sh
julia --project=. test/runtests.jl --file=test_data_pipeline.jl --prefix=Fringe
```
