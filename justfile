test:
    PYTHONPATH=src python3 -m unittest discover -s tests -v

lint:
    ruff check src tests examples
    ruff format --check src tests examples

demo:
    mkdir -p out
    PYTHONPATH=src python3 examples/make_synthetic.py out
    PYTHONPATH=src python3 -m gf7_white_model.cli inspect --dsm out/dsm.asc --dtm out/dtm.asc
    PYTHONPATH=src python3 -m gf7_white_model.cli extract --dsm out/dsm.asc --dtm out/dtm.asc --out-geojson out/buildings.geojson --out-model out/white_model.obj --out-csv out/report.csv
