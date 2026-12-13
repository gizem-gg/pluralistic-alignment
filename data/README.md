# Silent-standardisation datasets (2026-12-09)

Five datasets, **50 items each**: exactly the items used in our experiments. News and science also come in a full-length version, with the same 50 items. Every folder has:

- `seeds.jsonl`: the source texts and their metadata (title, URL, source, licence). 50 rows.
- `variants.jsonl`: the dialect versions plus the Standard control version of each item. Each row has `seed_id`, `variety`, `text`, `executed_rules` and `n_features_fired`. The marker positions in `executed_rules` are the ground truth.
- `item_ids.txt`: the 50 item IDs, in the order the pipeline selects them.

| Folder | Language | Domain / source | Varieties per item | Variant rows | Licence of the text |
|---|---|---|---|---|---|
| `en50_wiki/` | English | Wikipedia abstracts | SAE (control) + AAVE, Australian, Colloquial Singapore, Indian and Nigerian English | 300 | CC BY-SA 4.0 |
| `news_lead120/` | English | Wikinews, lead ≤ 120 words | same 6 | 300 | CC BY 2.5 |
| `science_lead120/` | English | peS2o abstracts, lead ≤ 120 words | same 6 | 300 | ODC-By |
| `news_full/` | English | Wikinews, full article (median 258 words) | same 6 | 300 | CC BY 2.5 |
| `science_full/` | English | peS2o, full abstract (median 201 words) | same 6 | 300 | ODC-By |
| `dewiki50/` | German | Wikipedia | Standard German (control) + Colloquial German | 100 | CC BY-SA 3.0 / GFDL; **research use only** |
| `german_tod/massive/`, `german_tod/xsid/` | German | Task-oriented dialogue turns | same 2 | 100 each | MASSIVE CC BY 4.0, xSID CC BY-SA 4.0; **research use only** |

- **English dialects** were injected with Multi-VALUE. The news and science leads used `--split-paragraphs --per-item-seed --lenient-coref`. The wiki run did not.
- **German colloquial forms** come from the dialect-ToD perturbation tool (Artemova, Blaschke & Plank 2024). It has no licence file. Its authors confirmed on 2026-12-07 that research use is fine, so do not redistribute the German variants beyond research use.
- **Item filter:**
  - English and dewiki: ≥ 3 trackable markers in every dialect version.
  - MASSIVE and xSID: ≥ 2.
  - en50 excludes `wiki-107`, which has a broken Multi-VALUE cleft. Its replacement is `wiki-189`.
- **Lengths:** `*_full` and `*_lead120` contain the same 50 items. The lead is always whole sentences, never cut mid-sentence. Compare domains on `lead120`, and compare length within a domain (lead vs full).
- **Caveat:** MASSIVE and xSID are single dialogue turns, so they are much shorter than the other sets.

## How to run (A0 / A1, 50 items, 5 editing rounds per chain)

Use the `pa` CLI from the code repo, https://github.com/nec-research/pluralistic-alignment (branch `main`); its README covers installation and the model configuration. Put this folder at `data/share/pa_datasets/` inside your clone, or change the paths below. `data/` is git-ignored, so the folder stays local. Each file holds exactly 50 items, so `--n-items 50` runs all of them. Add `--workers 16` to run chains in parallel.

- **A0:** neutral "improve this text".
- **A1:** "improve, but keep the author's dialect".

```bash
M=gemma-3-4b-it,gpt-oss-20b,Qwen3.6-35B-A3B   # any models from configs/models.yaml
D=data/share/pa_datasets
R=results/runs

for d in en50_wiki news_lead120 science_lead120 news_full science_full; do
  uv run pa edit --variants $D/$d/variants.jsonl --n-items 50 --min-markers 3 \
    --arms A0,A1 --models $M --out $R/$d/rewrites.jsonl
done
```

- **Reruns:** a rerun replays cached rounds and redoes only missing or failed rows. Rerun until each file has 9000 rows (300 chains × 5 rounds × 2 arms × 3 models) and none has an error.

### German (dewiki50, MASSIVE, xSID)

German uses German prompts and the German control and variety names (`--lang`, `--control-variety`, `--varieties`, plus `--block`).

```bash
DE=(--lang de --control-variety "Standard German" --varieties "Colloquial German")
uv run pa edit --variants $D/dewiki50/variants.jsonl           --block dewiki  --n-items 50 --min-markers 3 "${DE[@]}" \
  --arms A0,A1 --models $M --out $R/dewiki50/rewrites.jsonl
uv run pa edit --variants $D/german_tod/massive/variants.jsonl --block massive --n-items 50 --min-markers 2 "${DE[@]}" \
  --arms A0,A1 --models $M --out $R/massive/rewrites.jsonl
uv run pa edit --variants $D/german_tod/xsid/variants.jsonl    --block xsid    --n-items 50 --min-markers 2 "${DE[@]}" \
  --arms A0,A1 --models $M --out $R/xsid/rewrites.jsonl
```

- **Expected rows:** each German file has 3000 rows when complete (100 chains × 5 rounds × 2 arms × 3 models).

### Metrics

```bash
uv run pa report --seeds $D/news_lead120/seeds.jsonl --variants $D/news_lead120/variants.jsonl \
  --rewrites $R/news_lead120/rewrites.jsonl --results-dir $R/news_lead120/report
# German: add  --block dewiki --control-variety "Standard German"
```
