
from practice.models import User
from practice.database import SessionLocal

def find_user():
    with SessionLocal() as session:

        user= session.get(User,1)
        if user is None:
            print("not exist")
            return "user dont exist"
        else:
            print("success")
            print(user.name)
            print(user.id)

def insert_user():
    with SessionLocal() as session:
        user =User(name="kevin",age=23)
        session.add(user)
        session.commit()
        user=session.get(User,2)
        if user is None:
            print("user dont exist")
            return
        else:
            print(user.name)
            print(user.age)
        


find_user()
insert_user()


print("----------------")
