# Licenses and provenance

Copyright (c) 2026 bigjokker for the original material in this package.

- **Programs and Git configuration** (`reader.py`, `integrity.py`, `reader_core/*.py`, the programs under `regen/`,
  `.gitattributes`, `.gitignore`): MIT License, see [LICENSES/MIT.txt](LICENSES/MIT.txt).
- **Paper, documentation, data and verification artifacts** (`paper.pdf`, `paper.tex`, `README.md`, `VERIFY.md`,
  `LICENSE.md`, `CITATION.cff`, `SHA256SUMS`, `data/*.json`, `expected_output.txt`, the README files under `regen/`):
  Creative Commons Attribution 4.0 International, see [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt).

## Reused material and dependencies

- The reader uses only the Python 3.10+ standard library. The full regeneration programs under `regen/` name their own
  requirements in their README files.
- `integrity.py` is the MIT-licensed integrity checker of the author's edition *How many genera can one theta series
  meet?*, version 1.0.0 (2026), doi:10.5281/zenodo.25637876, with its list of files restamped for this package.
- `data/rank9_bank208.json` is a byte copy of the bank file of that edition (SHA-256
  eb6651aa73ac67fbdcc93993841986b93ab9085ec3e084caa610c8ff91773a92).
- The paper cites published works for the outside results it uses; no part of them is reproduced here.

## AI assistance and review status

The author used AI assistance in the research, proofs, programming, testing and writing of all material in this
package. This edition has no independent human referee report.
