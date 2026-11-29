Interface composition as an alternative score (Supplementary Section S7)

  ss_score.py DIR   nine pilot complexes: helix and strand fractions of every interface (from DIR/<PDB>.cif and DIR/<PDB>-assembly1.cif),
                    and exact supports of the reference events with the score from size, helix content, or helix plus strand content -> ss_score.json
  polarity.py DIR   fraction of polar or charged residues in every interface against its size (run after ss_score.py) -> polarity.json
  affinity_score.py DIR   scores from polar-apolar and apolar-apolar residue contacts and from Tyr, Gly, Ser residues in contact -> affinity_score.json (Table S10)
  contacts.py       mmCIF reader (same file as in ../incomplete)
Requirements: Python 3 with numpy and scipy. Downloads: https://files.rcsb.org/download/<PDB>.cif and <PDB>-assembly1.cif
