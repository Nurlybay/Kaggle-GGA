import torch
import time
from transformers import AutoTokenizer,AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Hello, my name is"
input_ids = tokenizer(text,return_tensors="pt")['input_ids']
model = AutoModelForCausalLM.from_pretrained("gpt2")
# print(model)
# print(5*'--',"Form weights")
# print(model.transformer.wte.weight.shape, " WTE")
# print(model.transformer.wpe.weight.shape, " WPE")
# print(model.transformer.h[0].attn.c_attn.weight.shape, " c_attn")
# print(model.transformer.h[0].attn.c_proj.weight.shape, " c_proj")
# print(model.config.n_head, model.config.n_embd)

with torch.no_grad():
    tok_emb = model.transformer.wte(input_ids)
    pos_emb = model.transformer.wpe(torch.arange(input_ids.shape[1]))
    h = tok_emb+pos_emb
    block = model.transformer.h[0]
    x = block.ln_1(h)
    y = x@block.attn.c_attn.weight + block.attn.c_attn.bias
    print(y.shape,"Shape Y")
    print(torch.allclose(y,block.attn.c_attn(x),atol=1e-4))
    # print(y,"Y")
    # print(block.attn.c_attn(x), "C_attn")
    q,k,v = y.split(768,dim=2)
    n = input_ids.shape[1]
    k = k.view(1,n, 12,64).transpose(1,2)
    q = q.view(1,n, 12,64).transpose(1,2)
    v = v.view(1,n, 12,64).transpose(1,2)
    out = model(input_ids, use_cache=True)
    print(torch.allclose(out.cache.layers[0].keys,k,atol=1e-4))
    print(torch.allclose(out.cache.layers[0].values,v,atol=1e-4))
    scores = q@k.transpose(-2,-1)/8

    mask = torch.tril(torch.ones(n,n))
    scores = scores.masked_fill(mask==0,float('-inf'))
    att = scores.softmax(dim=-1)
    print(att[0,0])
    print(att.sum(dim=-1))
    att = att@v
    print(att.shape)
    o = att.transpose(1,2).reshape(1,n,768)
    print(o.shape)
    c_proj = o@block.attn.c_proj.weight + block.attn.c_proj.bias
    h1 = h + c_proj
    x1 = block.ln_2(h1)
    y1 = x1@block.mlp.act.weight + block.mlp.act.bias
    block.mlp.act(y1)
    

#     out = model(input_ids,output_hidden_states=True)
# print(len(out.hidden_states))
# print(torch.allclose(h,out.hidden_states[0]))
# print(h.shape)