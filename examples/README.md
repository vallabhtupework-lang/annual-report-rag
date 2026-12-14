# Example outputs

Committed results of the **regex baseline** on the six fictional sample reports in `data/reports/`,
so you can see what the pipeline produces without installing anything.

| File | What it is |
|---|---|
| `entities_baseline.csv` | Every entity the baseline extracted: company, file, name, relation, ownership %, page |
| `scores_baseline.json` | Precision / recall / F1 per company and overall, plus each false positive and miss |

Regenerate them with:

```bash
PYTHONPATH=src python -m arrag extract data/reports/*.pdf --method baseline \
    --truth data/ground_truth/subsidiaries.csv --out examples
```

The RAG + LLM run needs an API key, so its outputs are not committed. Run it with `--method rag`
and the files appear in `outputs/`.
