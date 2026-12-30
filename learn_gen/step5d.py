import torch
import time
from transformers import AutoTokenizer,AutoModelForCausalLM
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Hello, my name is"
input_ids = tokenizer(text,return_tensors="pt")['input_ids']
model = AutoModelForCausalLM.from_pretrained("gpt2")

def block_forward(block,h):
    n = h.shape[1]
    x = block.ln_1(h)
    y = x@block.attn.c_attn.weight + block.attn.c_attn.bias
    q,k,v = y.split(768,dim=2)
    k = k.view(1,n, 12,64).transpose(1,2)
    q = q.view(1,n, 12,64).transpose(1,2)
    v = v.view(1,n, 12,64).transpose(1,2)
    scores = q@k.transpose(-2,-1)/8

    mask = torch.tril(torch.ones(n,n))
    scores = scores.masked_fill(mask==0,float('-inf'))
    att = scores.softmax(dim=-1)
    att = att@v
    o = att.transpose(1,2).reshape(1,n,768)
    c_proj = o@block.attn.c_proj.weight + block.attn.c_proj.bias
    h1 = h + c_proj
    x1 = block.ln_2(h1)
    y1 = x1@block.mlp.c_fc.weight + block.mlp.c_fc.bias
    x2 = block.mlp.act(y1)
    y2 = x2@block.mlp.c_proj.weight + block.mlp.c_proj.bias
    h2 = h1+y2
    return h2

with torch.no_grad():
    tok_emb = model.transformer.wte(input_ids)
    pos_emb = model.transformer.wpe(torch.arange(input_ids.shape[1]))
    h = tok_emb+pos_emb
    for block in model.transformer.h:
        h = block_forward(block,h)
    h = model.transformer.ln_f(h)
    logits = h@model.transformer.wte.weight.T
    out = model(input_ids)
    print(torch.allclose(out.logits,logits,atol=1e-3))
    print(logits.shape,"Shape logits")
    print(logits.argmax(2))
    print(out.logits.argmax(2))
    print(tokenizer.decode(logits[0,-1].argmax()))