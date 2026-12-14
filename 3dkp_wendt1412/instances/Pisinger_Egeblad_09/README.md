# Egeblad–Pisinger (2009) journal benchmarks

Source: https://hjemmesider.diku.dk/~pisinger/kp2d3d-data.zip
Linked as the journal-paper dataset at https://hjemmesider.diku.dk/~pisinger/codes.html

These 60 `ep3-*.3kp` files are copied verbatim from the archive's `ep3` directory. The adjacent JSON files preserve container dimensions, box dimensions, multiplicities, and explicit profits. IDs start at 1 for the project loader; synthetic coordinates and `gamma: 0` disable routing. No weights are added.

Use these instances for comparisons with Table 8 in Egeblad and Pisinger, Computers & Operations Research 36 (2009), 1026–1049. For example, the reported Best for `ep3-20-C-C-50.3kp` is 65,308.

The sibling `Pisinger_ep3D` folder contains a different dataset (`ep3d-*`): its source profits equal box volume plus 200, and its dimensions also differ. Its JSON conversion is faithful, but its objectives cannot be compared directly with the journal table. No rescaling of those objectives fixes the dataset mismatch.

The journal archive's numeric profits are authoritative for these conversions; no profits are regenerated from the prose formula in the paper.
