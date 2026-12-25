import torch
import time
from transformers import AutoTokenizer,AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Hello, my name is"
input_ids = tokenizer(text,return_tensors="pt")['input_ids']
model = AutoModelForCausalLM.from_pretrained("gpt2")
geo = input_ids
times = []
model(input_ids)
with torch.no_grad():
    for step in range(300):
        t0 = time.perf_counter()
        out = model(input_ids)
        input_ids = torch.cat([input_ids,torch.argmax(out.logits[0,-1]).view(1,1)],dim=1)
        
        dt = time.perf_counter() - t0
        times.append(dt*1000)
        if step%50==0:
            print("Step ", step, "Len ", input_ids.shape[1], "Time ",f"{dt*1000:.1f}")

# print(tokenizer.decode(input_ids[0,:])," From for")
print("All ", sum(times), "Mean first ten",sum(times[:10])/10, "Mean last ten ",sum(times[-10:])/10, "Difference ",(sum(times[-10:])/10)/(sum(times[:10])/10))
# ex = model.generate(geo,max_new_tokens = 20,do_sample=False)
# print(tokenizer.decode(ex[0,:]),"Only decode")

# print(input_ids)