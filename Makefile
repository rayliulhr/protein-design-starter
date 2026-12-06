test:
	python -m pytest -q
data:        ## rebuild the structure set from RCSB (needs network)
	PYTHONPATH=src python scripts/fetch_data.py
mpnn:        ## run upstream ProteinMPNN on the test set (needs torch)
	bash scripts/run_proteinmpnn.sh
analysis:    ## CV, design, ESMFold self-consistency (ESMFold calls are cached), then figures
	PYTHONPATH=src python scripts/run_analysis.py && PYTHONPATH=src python scripts/make_figures.py
