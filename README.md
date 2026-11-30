# ANN Search Visualizer

An interactive Streamlit application for learning the ANN concepts in the supplied chapter. It compares exact k-NN with teaching simulations for LSH buckets, IVF clusters, an HNSW-inspired graph walk, Annoy-style random projection trees, and product quantization.

The app shows a 2D point cloud, query vector, candidate set, returned neighbors, and Recall@k against exact k-NN. It also explains QPS, build time, index size, and algorithm selection trade-offs.

## Run locally on macOS or Linux

From this directory, create and activate a virtual environment before installing dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1` instead of the `source` command.

The examples use synthetic 2D points. Their search results and candidate counts are for teaching only; they are not representative performance benchmarks or full implementations of the named ANN libraries.
