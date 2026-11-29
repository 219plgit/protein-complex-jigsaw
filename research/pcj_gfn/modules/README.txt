Comparison of the exact model of 7ARC with the assembly modules of complex I known from experiment (Supplementary Section S10)

  modules_7arc.py     support and rank of the Q module, the N module core and their parts among all connected subcomplexes of the same size
  last_join.py        which chain is added last; how often the N module core and the Q module are still apart at the last join
  nucleated_7arc.py   the membrane arm added as a nucleus (docking chains assumed, three variants): mean position of every chain in the binding order
  c1_contacts.py DIR  interface networks of 7ARC and of the complete complex 7ARD from DIR/7ARC.cif and DIR/7ARD.cif (https://files.rcsb.org/download/7ARD.cif) -> c1_contacts.json;
                      docking.json lists the contacts between the peripheral arm and the rest of the complex
Requirements: Python 3 with numpy, scipy and PyTorch (imported by ../neural/common_v2.py). Keep this folder next to neural/. Each script takes one to a few minutes.
