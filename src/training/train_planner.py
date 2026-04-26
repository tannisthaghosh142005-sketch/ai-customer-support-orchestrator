# src/training/train_planner.py

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
import torch
import json
from datasets import Dataset
from src.data.unified_dataset import UnifiedCustomerSupportDataset

def infer_plan_from_response(response: str):
    """Simple heuristic to infer a plan from a support response."""
    plan = {"steps": [], "requires_human": False}
    if "check" in response.lower() or "status" in response.lower():
        plan["steps"].append({"tool": "order_lookup", "params": {}})
    if "refund" in response.lower():
        plan["steps"].append({"tool": "refund_process", "params": {}})
    if "human" in response.lower() or "agent" in response.lower():
        plan["requires_human"] = True
    
    if not plan["steps"] and not plan["requires_human"]:
        plan["steps"].append({"tool": "general_response", "params": {"content": response}})
    return plan

def prepare_planner_dataset(twitter_data):
    """
    Convert Twitter conversations into planner training examples.
    
    Format:
    Input: "User: {query}\nConversation history: {history}"
    Output: '{"steps": [{"tool": "search", "params": {...}}], "requires_human": false}'
    """
    examples = []
    
    for _, conv in twitter_data.iterrows():
        # Extract user query and agent response
        user_query = conv["text"] if "User_" in conv["text"] else None
        agent_response = conv["text"] if "Support:" in conv["text"] else None
        
        if user_query and agent_response:
            # Infer plan from agent's actions
            plan = infer_plan_from_response(agent_response)
            examples.append({
                "input": f"User: {user_query}",
                "output": json.dumps(plan)
            })
    
    return examples

def train_planner_with_lora(sample_frac: float = 0.1):
    # 1. Load base model (Phi-3-mini for fast inference)
    model_name = "microsoft/Phi-3-mini-4k-instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 2. LoRA configuration (parameter-efficient fine-tuning)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,  # rank
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # ~8M trainable parameters
    
    # 3. Prepare dataset
    loader = UnifiedCustomerSupportDataset()
    loader.load_all(sample_frac=sample_frac)
    twitter_data = loader.datasets["twitter"]
    train_examples = prepare_planner_dataset(twitter_data)
    
    # 4. Tokenize
    def tokenize_function(examples):
        inputs = tokenizer(
            examples["input"],
            truncation=True,
            max_length=512,
            padding="max_length"
        )
        outputs = tokenizer(
            examples["output"],
            truncation=True,
            max_length=256,
            padding="max_length"
        )
        inputs["labels"] = outputs["input_ids"]
        return inputs
    
    # 5. Training
    training_args = TrainingArguments(
        output_dir="./models/planner",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        report_to="tensorboard"
    )
    
    train_dataset = Dataset.from_list(train_examples)
    tokenized_dataset = train_dataset.map(tokenize_function, batched=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer
    )
    
    trainer.train()
    model.save_pretrained("./models/planner/final")
    
    return model