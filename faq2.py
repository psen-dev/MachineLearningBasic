import json
from datasets import Dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments
)

# Load FAQ data
with open("HDFC_Faq.txt", "r", encoding="utf-8") as f:
    data = json.load(f)

questions = [item["question"] for item in data]
answers = [item["answer"] for item in data]

dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers
})

# Load tokenizer and model
tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")


# Convert text to tokens
def preprocess(examples):
    inputs = [
        "question: " + q
        for q in examples["question"]
    ]

    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        examples["answer"],
        max_length=128,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


tokenized_dataset = dataset.map(
    preprocess,
    batched=True
)

# Training configuration
training_args = TrainingArguments(
    output_dir="./t5_hdfc",
    num_train_epochs=10,
    per_device_train_batch_size=4,
    save_strategy="epoch",
    logging_steps=10,
    learning_rate=5e-5,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

trainer.train()

# Save model
model.save_pretrained("hdfc_t5")
tokenizer.save_pretrained("hdfc_t5")

print("Training complete")