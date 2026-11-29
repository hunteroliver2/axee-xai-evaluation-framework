# Benchmark Datasets (CICIDS2017 & UNSW-NB15)

Due to file size and licensing terms, raw multi-gigabyte benchmark CSVs are not redistributed in this repository. Both datasets are publicly available from their original academic custodians:

1. **CICIDS2017 (80 Telemetry Features):**  
   Canadian Institute for Cybersecurity, University of New Brunswick.  
   Source: https://www.unb.ca/cic/datasets/ids-2017.html  
   Expected file: `data/raw/cicids2017_sample.csv`

2. **UNSW-NB15 (49 Telemetry Features):**  
   Australian Centre for Cyber Security, University of New South Wales.  
   Source: https://research.unsw.edu.au/projects/unsw-nb15-dataset  
   Expected file: `data/raw/unsw_nb15_sample.csv`

## Stratified Partition Schema (N = 1,000)
- **CICIDS2017 (`n = 500`):** 350 Training (70%) | 75 Validation (15%) | 75 Testing (15%)
- **UNSW-NB15 (`n = 500`):** 350 Training (70%) | 75 Validation (15%) | 75 Testing (15%)
