# ContractIQ Phase 2 — Group 1

CIS 641 project materials for ContractIQ, an enterprise contract-risk review workflow focused on **Cap on Liability** language in commercial contracts.

## Contents

- `ContractIQ_Business_Requirements_Phase2.pdf` — Phase 2 business requirements
- `Project Debrief_Phase 2 _ContractIQ_Gourp 1.pdf` — project debrief
- `Architectural diagram(ContractIQ)_for Phase 1.png` — Phase 1 architecture
- `Architechtutal diagram_Phase 2 _ContractIQ_Gourp 1.png` — Phase 2 architecture
- `Screen Recording 2026-12-02 at 12.44.13 PM.mov` — demo recording (stored with Git LFS)
- `BIGDATA_PROJECT/` — cap-on-liability modeling pipeline, CUAD data, trained model, and reports

## Run the model

```bash
cd BIGDATA_PROJECT
pip install -r requirements.txt
python contractiq_cap_liability.py
```

The clause labels come from the [Contract Understanding Atticus Dataset (CUAD) v1](https://www.atticusprojectai.org/cuad), released under CC BY 4.0.
