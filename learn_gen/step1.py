import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Hello, my name is"
input_ids = tokenizer(text,return_tensors="pt")
model = AutoModelForCausalLM.from_pretrained("gpt2")

with torch.no_grad():
    out = model(input_ids['input_ids'])

print(tokenizer.decode(torch.argmax(out.logits[0,-1])))

# print(input_ids)