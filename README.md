# ContractIQ Project

CIS 641 project materials for ContractIQ, an enterprise contract-risk review workflow focused on **Cap on Liability** language in commercial contracts.

## Contents

- `Architectural diagram(ContractIQ)_for Phase 1.png` — Phase 1 architecture
- `Architechtutal diagram_Phase 2 _ContractIQ_Gourp 1.png` — Phase 2 architecture
- `BIGDATA_PROJECT/` — cap-on-liability modeling pipeline, CUAD data, trained model, and reports

## Run the model

```bash
cd BIGDATA_PROJECT
pip install -r requirements.txt
python contractiq_cap_liability.py
```

The clause labels come from the [Contract Understanding Atticus Dataset (CUAD) v1](https://www.atticusprojectai.org/cuad), released under CC BY 4.0.
