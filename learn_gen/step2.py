import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Hello, my name is"
input_ids = tokenizer(text,return_tensors="pt")['input_ids']
model = AutoModelForCausalLM.from_pretrained("gpt2")
geo = input_ids
with torch.no_grad():
    for _ in range(20):
        
        out = model(input_ids)


        input_ids = torch.cat([input_ids,torch.argmax(out.logits[0,-1]).view(1,1)],dim=1)
        print(input_ids.shape," Shape")
        
print(tokenizer.decode(input_ids[0,:])," From for")

ex = model.generate(geo,max_new_tokens = 20,do_sample=False)
print(tokenizer.decode(ex[0,:]),"Only decode")

# print(input_ids)