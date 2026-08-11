"""Fine-tune GPT-2 on SQuAD for the Module 3/7 text generation API.

We turn each SQuAD (question, context, answer) triple into a single
training string that mimics a friendly Q&A assistant:

    Question: {question}
    Context: {context}
    Answer: That is a great question! {answer} Let me know if you have
    any other questions!

Fine-tuning GPT-2 on this format teaches it to continue a "Question: ...
Context: ..." prompt with an answer in that same style, which is what the
text generation API serves at inference time.

Usage:
    python Assignment5/train_gpt2_squad.py --epochs 3
"""

import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "openai-community/gpt2"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "models" / "gpt2-squad-formatted"
MAX_LENGTH = 512


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 on SQuAD for question-answering text generation.")
    parser.add_argument("--num-examples", type=int, default=3000, help="Number of SQuAD training examples to use.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5, help="AdamW learning rate.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1: load only the first `num_examples` rows of SQuAD's train
    # split, which keeps this trainable on a laptop CPU in a reasonable
    # amount of time.
    dataset = load_dataset("rajpurkar/squad", split=f"train[:{args.num_examples}]")
    print(f"Loaded {len(dataset)} SQuAD examples.")

    # Step 2: format each example into the "Question / Context / Answer"
    # prompt string described above, skipping any example that has no
    # answer.
    def format_batch(examples):
        texts = []
        for question, context, answers in zip(examples["question"], examples["context"], examples["answers"]):
            answer_texts = answers["text"]
            if not answer_texts:
                continue
            texts.append(
                f"Question: {question}\n"
                f"Context: {context}\n"
                f"Answer: That is a great question! {answer_texts[0]} Let me know if you have any other questions!"
            )
        return {"text": texts}

    dataset = dataset.map(format_batch, batched=True, remove_columns=dataset.column_names)
    print(f"{len(dataset)} examples remain after dropping unanswered questions.")

    # Step 3: tokenize with GPT-2's tokenizer. GPT-2 has no pad token by
    # default, so we reuse eos_token as the pad token, the standard
    # workaround for causal LM fine-tuning.
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH
        )

    tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])

    # Step 4: a causal LM data collator (mlm=False) builds the shifted
    # input/label pairs GPT-2 needs for next-token prediction.
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        save_strategy="epoch",
        logging_steps=50,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        processing_class=tokenizer
    )

    trainer.train()

    # Step 5: save the final model and tokenizer so the text generation
    # API can load them directly from output_dir.
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print("Training complete.")
    print(f"Model saved to {output_dir}")


if __name__ == "__main__":
    main()
