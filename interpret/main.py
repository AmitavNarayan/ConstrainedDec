import tyro
from interpret.configs import *


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    if cfg.origin == "mlx":
        from interpret.mlx_interpreter import MLXInterpreter as Interpreter
    else:
        from interpret.cuda_interpreter import CUDAInterpreter as Interpreter
    save(cfg, Interpreter(cfg).interpret(cfg.prompts()))