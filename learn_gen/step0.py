
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Привет, меня зовут Нурик"
enc = tokenizer.encode(text)
print(enc)
s = ''
for tok_id in enc:
    print(tok_id,"->",repr(tokenizer.decode([tok_id])))
    s+=tokenizer.decode([tok_id])

print(s==text)
print(tokenizer.decode(enc) == text)