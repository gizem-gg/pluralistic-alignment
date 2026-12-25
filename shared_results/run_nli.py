import runpy
import torch

torch.jit.script = lambda fn, *args, **kwargs: fn  # run as plain Python
runpy.run_path("score_chains.py", run_name="__main__")
