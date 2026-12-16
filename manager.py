class Backend:
    def __init__(self):
        self.errors = 0
        self.relaunches = 0

    def record_error(self):
        self.errors+=1

    def record_ok(self):
        self.errors = 0
    def needs_relaunch(self):
        if self.errors>=3 and self.relaunches<2:
            return True
        else:
            return False
    def relaunch(self):
        self.relaunches+=1
        self.errors=0
        print("Перезапуск")
        
if __name__=="__main__":
        
    b = Backend()

    for event in ['e','e','e','e','e', 'ok', 'e','e','e', 'e','e','e', 'e','e','e']:
        if event == 'e':
            b.record_error()
        else:
            b.record_ok()
        if b.needs_relaunch():
            b.relaunch()
    print(b.errors, b.relaunches)