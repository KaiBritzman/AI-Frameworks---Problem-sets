from kanren import *

parent = Relation()

facts(parent,
    ("Homer", "Bart"),
    ("Abe", "Homer"))

def grandparent(x, z):
    y = var()
    return lall(     
    parent(x, y),
    parent(y, z))

x = var()

print(run(0, x, parent("Homer", x)))

