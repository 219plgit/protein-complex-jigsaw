Assembly pathways up to symmetry (Supplementary Section S7; the option --same of pcjigsaw-analyse)

  symmetry_examples.py     haemoglobin from the interfaces of PDB 2QSP (examples/analyse/haemoglobin_2qsp_interfaces.csv), and idealised
                           networks of rings: number of symmetries, assembly trees, trees up to symmetry, and the support of one copy and
                           of any copy of a dimer  -> symmetry_examples.json, symmetry_examples.log (about 5 seconds)
The rings are idealised networks, drawn to show how the reduction grows with the number of symmetries; haemoglobin uses the interfaces of a
deposited structure. tests/test_analyse.py compares the tool with an explicit listing of every assembly tree on random models.
