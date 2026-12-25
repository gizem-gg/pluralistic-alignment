import runpy
from sentence_transformers import SentenceTransformer
from pluralistic_alignment.metrics import semantic

semantic.load_embedder = lambda: SentenceTransformer(
    "intfloat/multilingual-e5-large",
    prompts={"q": "query: "}, default_prompt_name="q",
    model_kwargs={"dtype": "float32"},
)
runpy.run_path("score_chains.py", run_name="__main__")
