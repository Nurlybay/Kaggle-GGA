def parse(text):
    ops = []
    for part in text.split(';'):
        words = part.split()
        if not words:
            continue
        if words[0] == 'click' and len(words)>=3:
            try:
                ops.append({'op':'click','x':int(words[1]),'y':int(words[2])})
            except Exception as e:
                print(repr(e))
        elif words[0] == 'press' and len(words)>=2:
            try:
                ops.append({'op':'key','key':words[1]})
            except Exception as e:
                print(repr(e))
        # если words[0] == 'click' и слов хватает:
        #     добавь {'op': 'click', 'x': int(...), 'y': int(...)}
        # если words[0] == 'press':
        #     добавь {'op': 'key', 'key': words[1]}
    return ops

print(parse('click 400'))
print(parse('press'))
print(parse('click abc def'))
print(parse('click abc def; press w'))