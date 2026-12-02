from trl import SFTTrainer
from datasets import load_dataset
SFTTrainer(model="Qwen3-4B-Instruct-2507", train_dataset=load_dataset("", split="train")).train()