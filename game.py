class Agent:
    def __init__(self):
        # запомни last_elapsed и счётчик steps
        self.last_elapsed = 0
        self.steps = 0

    def step(self, el):
        if el < self.last_elapsed:
            print('Новая игра')
            self.steps = 0
            
    
        self.steps+=1
        self.last_elapsed = el
        print("el",el,"steps",self.steps)
        # если часы пошли назад: напечатать 'новая игра' и обнулить steps
        # увеличить steps
        # запомнить el
        # напечатать el и steps

agent = Agent()
for el in [0.0, 0.3, 0.6, 0.9, 0.0, 0.3]:
    agent.step(el)