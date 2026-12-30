# Verification

Problems with a known answer, solved through pycanha's public API and compared
with that answer. The cases, their sources, how each tolerance is set and the
last results are in the documentation: [`doc/verification.rst`](../doc/verification.rst).

```
python -m verification                     # from the root of the repository
python -m verification --case conduction   # only the cases with this text in their name
python -m verification --list              # the cases and their sources
python -m verification --csv doc/verification_results.csv   # refresh the table of the documentation
```

It exits with 1 if a result is outside its tolerance. `tests/test_verification.py`
runs every case with fewer rays, which widens the tolerance of the traced ones.

To add a case, write a function that returns its `Check`s and add a `Case` with its
source to the `CASES` of a module. Use the helpers of `checks.py` for the tolerance:
if a result falls outside, the case has found something, and the tolerance stays.
