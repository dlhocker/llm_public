# fine tuning and LLM to convert natrual language request into sql prompts. 
# This used to be a stock tutorial from google for learning QLoRA, but they recently updated their docs and I can't fine it

from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "merged_model"

# load dataset
print('logging in')
from huggingface_hub import login
login()

# load dataset: will convert human requests into sql commands
print('formatting dataset')
from datasets import load_dataset

# System message for the assistant
system_message = """You are a text to SQL query translator. Users will ask you questions in English and you will generate a SQL query based on the provided SCHEMA."""

# User prompt that combines the user query and the schema
user_prompt = """Given the <USER_QUERY> and the <SCHEMA>, generate the corresponding SQL command to retrieve the desired data, considering the query's syntax, semantics, and schema constraints.

<SCHEMA>
{context}
</SCHEMA>

<USER_QUERY>
{question}
</USER_QUERY>
"""
def create_conversation(sample, idx):
  return {
    "messages": [
      {"role": "system", "content": system_message},
      {"role": "user", "content": user_prompt.format(question=sample["sql_prompt"], context=sample["sql_context"])},
      {"role": "assistant", "content": sample["sql"]}
    ]
  }

# Load dataset from the hub
dataset = load_dataset("philschmid/gretel-synthetic-text-to-sql", split="train")
dataset = dataset.select(range(1250))

# Convert dataset to OAI messages
print('dataset type before')
print(type(dataset))
dataset = dataset.map(create_conversation, with_indices=True, remove_columns=dataset.features)
print('dataset type before after')
print(type(dataset))
# split dataset into 80% training samples and 20% test samples
dataset = dataset.train_test_split(test_size=0.2, shuffle=False)


print('loading model')
# Load Model with PEFT adapter. try this since
model = AutoModelForCausalLM.from_pretrained(model_id, low_cpu_mem_usage=True)
old_model = 'google/gemma-3-1B-it'
tokenizer = AutoTokenizer.from_pretrained(old_model)


from random import randint
import re
from transformers import GenerationConfig, pipeline

config = GenerationConfig.from_pretrained(model_id)
config.max_new_tokens = 256
config.eos_token_id = [tokenizer.convert_tokens_to_ids("<turn|>")]
print('number of return sequences')
print(config.num_return_sequences)


# Load the model and tokenizer into the pipeline
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Load a random sample from the test dataset
rand_idx = randint(0, len(dataset["test"]))
test_sample = dataset["test"][rand_idx]

print('sample in the data')
print(test_sample)
key = 'messages'

# Convert as test example into a prompt with the Gemma template
prompt = tokenizer.apply_chat_template(test_sample[key], tokenize=False, add_generation_prompt=True)
print(prompt)

# Generate our SQL query.
outputs = pipe(text_inputs=prompt, generation_config=config)

# Extract the user query and original answer
print(f"Context:\n", re.search(r'<SCHEMA>\n(.*?)\n</SCHEMA>', test_sample[key][1]['content'], re.DOTALL).group(1).strip())
print(f"Query:\n", re.search(r'<USER_QUERY>\n(.*?)\n</USER_QUERY>', test_sample[key][1]['content'], re.DOTALL).group(1).strip())
print(f"Original Answer:\n{test_sample[key][2]['content']}")
print(f"Generated Answer:\n{outputs[0]['generated_text'][len(prompt):].strip().removesuffix("<turn|>")}")



print('raw outputs:')
print(outputs)