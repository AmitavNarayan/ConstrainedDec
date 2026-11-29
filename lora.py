'''
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
import argparse

t = SFTTrainer(
    model="/scratch/an4245/Llama-3.1-Tulu-3-8B-Instruct",
    train_dataset=load_dataset("json", data_files="train.jsonl", split="train"),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    args=SFTConfig(output_dir="/scratch/an4245/lora-instruct", bf16=True, gradient_checkpointing=True,
                   per_device_train_batch_size=4, gradient_accumulation_steps=4,
                   num_train_epochs=1, learning_rate=1e-4),
)
t.train()
t.save_model()

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    '''