from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import torch

def prepare_dataset(texts, labels=None):
    """Convert text data into Hugging Face dataset."""
    data_dict = {"text": texts}
    if labels is not None:
        data_dict["label"] = labels
    return Dataset.from_dict(data_dict)

def train_classifier(texts, labels, model_name="distilbert-base-uncased", output_dir="output"):
    """Train a simple classifier with HuggingFace Transformers."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = prepare_dataset(texts, labels)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length")

    dataset = dataset.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(set(labels)))

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        per_device_train_batch_size=4,
        num_train_epochs=1
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset
    )

    trainer.train()
    return model
