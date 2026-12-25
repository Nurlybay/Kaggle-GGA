import torch
import time
from transformers import AutoTokenizer,AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Hello, my name is"
input_ids = tokenizer(text,return_tensors="pt")['input_ids']
model = AutoModelForCausalLM.from_pretrained("gpt2")
# geo = input_ids
times = []

all_text = input_ids


with torch.no_grad():
    out = model(input_ids,use_cache=True)
    out = model(input_ids,use_cache=True)

    # print(type(out.cache)," Past key values")
    # print(out.cache.get_seq_length()," Get seq length")
    # print(len(out.cache.layers))              # сколько слоёв
    # print(out.cache.layers[0].keys.shape)     # K первого слоя
    # print(out.cache.layers[0].values.shape)
    for step in range(300):
        t0 = time.perf_counter()
        new_tok = torch.argmax(out.logits[0,-1]).view(1,1)
        all_text = torch.cat([all_text,new_tok],dim=1)
        out = model(new_tok,cache=out.cache,use_cache = True)
        dt = time.perf_counter() - t0
        times.append(dt*1000)

        if step%50==0:

            print(out.cache.get_seq_length(),"Cache",all_text.shape[1], " Length")
        
# print(tokenizer.decode(all_text[0,:]),"From ")
# ex = model.generate(input_ids,max_new_tokens = 20,do_sample=False)
# print(tokenizer.decode(ex[0,:]),"Only decode")

print("All ", sum(times), "Mean first ten",sum(times[:10])/10, "Mean last ten ",sum(times[-10:])/10, "Difference ",(sum(times[-10:])/10)/(sum(times[:10])/10))